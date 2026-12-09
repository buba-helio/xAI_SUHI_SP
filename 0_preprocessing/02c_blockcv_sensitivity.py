# -*- coding: utf-8 -*-
"""
02c_blockcv_sensitivity.py -- UHI São Paulo
================================================
Sensitivity analysis for spatial cross-validation block size.

Methodology (Valavi et al., 2019 -- blockCV):
  -> Loops over candidate block sizes
  -> For each: builds spatial blocks, runs K-fold spatial CV with buffer
  -> Trains Random Forest with FIXED hyperparameters
  -> Records mean CV RMSE, R2, MAE across folds
  -> Plots elbow/plateau curve so the user can visually choose block size

The "right" block size is where the CV error stabilises (plateaus) --
smaller blocks produce over-optimistic estimates due to spatial leakage.

Outputs -> outputs/0_preprocessing/
  blockcv_sensitivity.csv   -- metrics per block size
  blockcv_elbow.png         -- elbow/plateau chart

Author : Helio
Project: Detection and Typology of Urban Heat Islands -- São Paulo
"""

import sys
import gc
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.features import rasterize as _rasterize
from scipy.ndimage import binary_dilation
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union
from shapely.prepared import prep
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    RASTER_FILES, TARGET, BOUNDARY_PATH, OUTPUT_DIR,
    RESAMPLING_METHODS, SEED, MODEL_PREDICTORS,
)

# =============================================================================
# PARAMETERS
# =============================================================================

# Candidate block sizes to test (metres) — 600 m steps, 0.6-6.0 km
BLOCK_SIZES_M = [600, 1200, 1800, 2400, 3000, 3600, 4200, 4800, 5400, 6000]
BUFFER_FRAC = 0.3

# Block size actually adopted by the model (script 04) — highlighted in the charts
REF_BLOCK_M  = 3000

X_PAD_FRAC = 0.04

# Cross-validation
N_FOLDS = 5               # fewer folds = faster sensitivity scan
TEST_FRAC = 0.2            # holdout fraction

# Fixed Random Forest hyperparameters
RF_PARAMS = dict(
    n_estimators=100,
    max_features="sqrt",
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)

# Features used by the model (derived from config.MODEL_PREDICTORS)
FEATURES = MODEL_PREDICTORS

OUT_DIR = OUTPUT_DIR / "0_preprocessing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 150

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


def build_block_grid(block_size_m, pixel_size_m, height, width, bounds,
                     boundary_prep, ref_crs):
    """Build a spatial block grid over the raster extent.

    Returns
    -------
    blocks_gdf : GeoDataFrame
    inside_blocks : set of (row, col) tuples for blocks fully inside SP
    block_size_px : int
    """
    block_size_px = max(1, int(block_size_m / pixel_size_m))
    n_blocks_row = int(np.ceil(height / block_size_px))
    n_blocks_col = int(np.ceil(width / block_size_px))

    blocks = []
    for br in range(n_blocks_row):
        for bc in range(n_blocks_col):
            x_min = bounds.left + bc * block_size_px * pixel_size_m
            x_max = bounds.left + (bc + 1) * block_size_px * pixel_size_m
            y_max = bounds.top - br * block_size_px * pixel_size_m
            y_min = bounds.top - (br + 1) * block_size_px * pixel_size_m
            geom = shapely_box(x_min, y_min, x_max, y_max)

            inside = boundary_prep.contains(geom)
            inter = boundary_prep.intersects(geom)
            partial = inter and (not inside)
            outside = not inter

            blocks.append((br, bc, geom, inside, partial, outside))

    blocks_gdf = gpd.GeoDataFrame(
        blocks,
        columns=["block_r", "block_c", "geometry", "inside", "partial", "outside"],
        crs=ref_crs,
    )

    inside_blocks = set(zip(
        blocks_gdf.loc[blocks_gdf["inside"], "block_r"].astype(int),
        blocks_gdf.loc[blocks_gdf["inside"], "block_c"].astype(int),
    ))

    n_inside = len(inside_blocks)
    n_partial = len(blocks) - n_inside - int(blocks_gdf["outside"].sum())
    print(f"    Grid: {n_blocks_row}x{n_blocks_col} | "
          f"inside={n_inside}  partial={n_partial}  "
          f"block_px={block_size_px}")

    return blocks_gdf, inside_blocks, block_size_px


def build_pixel_arrays(rasters, nodata_map, sp_mask, features, inside_blocks,
                       block_size_px):
    """Extract X, y, coords for all valid pixels in inside-only blocks.

    Returns
    -------
    X : (n_pixels, n_features) float32
    y : (n_pixels,) float32
    coords : (n_pixels, 2) int32  -- (row, col)
    """
    valid_mask = np.ones(sp_mask.shape, dtype=bool)
    for name in [TARGET] + features:
        arr = rasters[name]
        valid_mask &= ~np.isnan(arr)
        valid_mask &= ~_is_nodata(arr, nodata_map.get(name))
    master_mask = valid_mask & sp_mask

    rows_px, cols_px = np.where(master_mask)
    block_r_px = rows_px // block_size_px
    block_c_px = cols_px // block_size_px

    in_inside = np.array(
        [(int(r), int(c)) in inside_blocks
         for r, c in zip(block_r_px, block_c_px)], dtype=bool
    )
    rows_px = rows_px[in_inside]
    cols_px = cols_px[in_inside]

    X = np.column_stack(
        [rasters[n][rows_px, cols_px] for n in features]
    ).astype("float32")
    y = rasters[TARGET][rows_px, cols_px].astype("float32")
    coords = np.column_stack([rows_px, cols_px]).astype("int32")

    return X, y, coords


def spatial_cv_folds(inside_blocks, train_frac, n_folds, seed):
    """Split inside blocks into train holdout and K-fold CV folds.

    Returns
    -------
    train_blocks_set, test_blocks_set : set of (r, c)
    fold_assignments : list of dict with 'val_blocks_set', 'train_blocks_set'
    """
    inside_list = sorted(list(inside_blocks))
    n_test = max(1, int(len(inside_list) * (1 - train_frac)))
    rng_cv = np.random.default_rng(seed)
    idx_shuf = rng_cv.permutation(len(inside_list))
    test_idx = idx_shuf[:n_test]
    train_idx = idx_shuf[n_test:]

    train_blocks_list = [inside_list[i] for i in train_idx]
    test_blocks_list = [inside_list[i] for i in test_idx]
    train_blocks_set = set(train_blocks_list)
    test_blocks_set = set(test_blocks_list)

    # K-fold on train blocks only
    train_unique = np.array(train_blocks_list)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_assignments = []
    for val_block_idx, _ in kf.split(train_unique):
        val_set = set(map(tuple, train_unique[val_block_idx]))
        tr_set = train_blocks_set - val_set
        fold_assignments.append({
            "val_blocks_set": val_set,
            "train_blocks_set": tr_set,
        })

    return train_blocks_set, test_blocks_set, fold_assignments


def run_one_cv_fold(X, y, coords, block_size_px, buffer_px,
                    train_blocks_set, val_blocks_set):
    """For one CV fold, apply buffer exclusion and return train/val masks.

    Buffer: Chebyshev (square) dilation of validation blocks.
    Pixels in the buffer zone are excluded from training.

    Returns
    -------
    mask_train : bool array
    mask_val   : bool array
    n_train, n_buffer, n_val : int
    """
    br = coords[:, 0] // block_size_px
    bc = coords[:, 1] // block_size_px

    mask_val = np.array(
        [(int(r), int(c)) in val_blocks_set for r, c in zip(br, bc)],
        dtype=bool
    )
    mask_fold_train = np.array(
        [(int(r), int(c)) in train_blocks_set for r, c in zip(br, bc)],
        dtype=bool
    )

    # Build validation grid for buffer dilation
    r0 = coords[:, 0].min()
    c0 = coords[:, 1].min()
    H = int(coords[:, 0].max() - r0 + 1)
    W = int(coords[:, 1].max() - c0 + 1)

    r_loc = (coords[:, 0] - r0).astype(int)
    c_loc = (coords[:, 1] - c0).astype(int)

    val_grid = np.zeros((H, W), dtype=bool)
    val_grid[r_loc[mask_val], c_loc[mask_val]] = True

    struct = np.ones((2 * buffer_px + 1, 2 * buffer_px + 1), dtype=bool)
    buf_grid = binary_dilation(val_grid, structure=struct)

    in_buffer = buf_grid[r_loc, c_loc]
    mask_buffer = in_buffer & ~mask_val
    mask_train = mask_fold_train & ~in_buffer

    n_train = int(mask_train.sum())
    n_buffer = int(mask_buffer.sum())
    n_val = int(mask_val.sum())

    return mask_train, mask_val, n_train, n_buffer, n_val


def run_block_cv(block_size_m, buffer_frac, inside_blocks, block_size_px,
                 pixel_size_m, rasters, nodata_map, sp_mask, features,
                 n_folds, train_frac, seed):
    """Full spatial CV for one block size.

    Returns
    -------
    metrics : dict with keys "RMSE", "R2", "MAE", "RMSE_sem", "R2_sem", "MAE_sem",
              "n_inside_blocks", "block_size_m", "buffer_m", "status"
    """
    buffer_m = block_size_m * buffer_frac
    buffer_px = max(1, int(np.ceil(buffer_m / pixel_size_m)))

    # Build pixel arrays
    X_all, y_all, coords_all = build_pixel_arrays(
        rasters, nodata_map, sp_mask, features, inside_blocks, block_size_px
    )

    if len(y_all) < 500:
        return {"status": "too_few_pixels", "n_pixels": len(y_all),
                "block_size_m": block_size_m, "buffer_m": buffer_m}

    # Train/holdout split + K-fold
    # n_folds_actual computed from TRAIN blocks (after holdout split), not total
    n_inside = len(inside_blocks)
    n_train_blocks = max(1, int(n_inside * train_frac))
    n_folds_actual = min(n_folds, n_train_blocks - 1)
    if n_folds_actual < 2:
        return {"status": "too_few_blocks", "n_inside_blocks": n_inside,
                "block_size_m": block_size_m, "buffer_m": buffer_m}

    train_blocks_set, test_blocks_set, fold_assignments = spatial_cv_folds(
        inside_blocks, train_frac, n_folds_actual, seed
    )

    # Identify train pixels
    br = coords_all[:, 0] // block_size_px
    bc = coords_all[:, 1] // block_size_px
    in_train = np.array(
        [(int(r), int(c)) in train_blocks_set for r, c in zip(br, bc)],
        dtype=bool
    )
    X_tr = X_all[in_train]
    y_tr = y_all[in_train]
    coords_tr = coords_all[in_train]

    # Run CV folds
    fold_rmse, fold_r2, fold_mae = [], [], []

    for fa in fold_assignments:
        mask_train, mask_val, n_tr, n_buf, n_val = run_one_cv_fold(
            X_tr, y_tr, coords_tr, block_size_px, buffer_px,
            fa["train_blocks_set"], fa["val_blocks_set"]
        )

        if mask_train.sum() < 100 or mask_val.sum() < 10:
            continue  # skip degenerate folds

        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(X_tr[mask_train], y_tr[mask_train])
        y_pred = rf.predict(X_tr[mask_val])

        fold_rmse.append(np.sqrt(mean_squared_error(y_tr[mask_val], y_pred)))
        fold_r2.append(r2_score(y_tr[mask_val], y_pred))
        fold_mae.append(mean_absolute_error(y_tr[mask_val], y_pred))

        del rf; gc.collect()

    if len(fold_rmse) < 2:
        return {"status": "not_enough_valid_folds",
                "n_valid_folds": len(fold_rmse),
                "block_size_m": block_size_m, "buffer_m": buffer_m}

    return {
        "status": "ok",
        "block_size_m": block_size_m,
        "buffer_m": buffer_m,
        "n_inside_blocks": n_inside,
        "n_pixels": len(y_tr),
        "n_valid_folds": len(fold_rmse),
        "RMSE": np.mean(fold_rmse),
        "RMSE_sem": np.std(fold_rmse) / np.sqrt(len(fold_rmse)),
        "R2": np.mean(fold_r2),
        "R2_sem": np.std(fold_r2) / np.sqrt(len(fold_r2)),
        "MAE": np.mean(fold_mae),
        "MAE_sem": np.std(fold_mae) / np.sqrt(len(fold_mae)),
    }


def find_elbow(x_vals, y_vals):
    """Return the index of the elbow point in a curve."""
    if len(x_vals) < 3:
        return None

    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)

    # Sort by x (block size)
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    # Normalise to [0, 1] so x and y contribute equally to curvature
    x_n = (x - x.min()) / (x.max() - x.min() + 1e-9)
    y_n = (y - y.min()) / (y.max() - y.min() + 1e-9)

    # Compute bending angle at each interior point
    # Sharp bend → large angle → elbow
    angles = []
    for i in range(1, len(x_n) - 1):
        v1 = np.array([x_n[i] - x_n[i - 1], y_n[i] - y_n[i - 1]])
        v2 = np.array([x_n[i + 1] - x_n[i], y_n[i + 1] - y_n[i]])
        v1_u = v1 / (np.linalg.norm(v1) + 1e-9)
        v2_u = v2 / (np.linalg.norm(v2) + 1e-9)
        cos_angle = np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)
        angle = np.arccos(cos_angle)  # 0 = straight line, pi = U-turn
        angles.append(angle)

    elbow_idx = int(np.argmax(angles)) + 1  # +1 because angles[0] = point[1]
    return elbow_idx


# =============================================================================
# STEP 0 -- LOAD DATA (shared across all block sizes)
# =============================================================================

print("\n" + "=" * 65)
print("02c -- BLOCK-CV SENSITIVITY ANALYSIS -- UHI São Paulo")
print("=" * 65)
print(f"\nBlock sizes to test: {BLOCK_SIZES_M}")
print(f"Buffer fraction: {BUFFER_FRAC}")
print(f"CV folds: {N_FOLDS}  |  RF: {RF_PARAMS}")
print(f"Features: {FEATURES}")

# -- Load LST as reference grid -----------------------------------------------
rasters, nodata_map = {}, {}
with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_transform = src.transform
    ref_crs = src.crs
    ref_shape = (src.height, src.width)
    rasters[TARGET] = src.read(1).astype("float32")
    nodata_map[TARGET] = src.nodata
    meta = src.meta.copy()
    bounds = src.bounds

pixel_size_m = abs(ref_transform.a)
height, width = ref_shape
print(f"\nPixel size: {pixel_size_m:.2f} m")
print(f"Grid: {width} x {height}")

# -- Load predictors ----------------------------------------------------------
for name in FEATURES:
    with rasterio.open(RASTER_FILES[name]) as src:
        aligned = (
            src.crs == ref_crs
            and src.transform == ref_transform
            and src.shape == ref_shape
        )
        if aligned:
            rasters[name] = src.read(1).astype("float32")
            nodata_map[name] = src.nodata
        else:
            vrt_opts = dict(
                crs=ref_crs, transform=ref_transform,
                width=width, height=height,
                resampling=RESAMPLING_METHODS.get(name),
            )
            with WarpedVRT(src, **vrt_opts) as vrt:
                rasters[name] = vrt.read(1).astype("float32")
                nodata_map[name] = src.nodata

# -- SP boundary + mask -------------------------------------------------------
boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != ref_crs:
    boundary = boundary.to_crs(ref_crs)

boundary_union = unary_union(boundary.geometry)
boundary_prep = prep(boundary_union)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=ref_shape, transform=ref_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)
print(f"SP mask: {sp_mask.sum():,} pixels")

# =============================================================================
# STEP 1 -- LOOP OVER BLOCK SIZES
# =============================================================================

print("\n" + "=" * 65)
print("Running spatial CV for each block size ...")
print("=" * 65)

all_results = []

for i, block_m in enumerate(BLOCK_SIZES_M):
    t0 = time.time()
    buffer_m = block_m * BUFFER_FRAC
    print(f"\n[{i+1}/{len(BLOCK_SIZES_M)}] Block = {block_m} m | "
          f"Buffer = {buffer_m:.0f} m")

    # Build block grid for this size
    blocks_gdf, inside_blocks, block_size_px = build_block_grid(
        block_m, pixel_size_m, height, width, bounds, boundary_prep, ref_crs
    )

    if len(inside_blocks) < 3:
        print(f"    SKIP: only {len(inside_blocks)} inside blocks (need >= 3)")
        all_results.append({
            "block_size_m": block_m, "buffer_m": buffer_m,
            "n_inside_blocks": len(inside_blocks),
            "status": "too_few_blocks",
        })
        continue

    # Run spatial CV
    res = run_block_cv(
        block_m, BUFFER_FRAC, inside_blocks, block_size_px,
        pixel_size_m, rasters, nodata_map, sp_mask, FEATURES,
        N_FOLDS, 1 - TEST_FRAC, SEED,
    )

    elapsed = time.time() - t0
    all_results.append(res)

    if res["status"] == "ok":
        print(f"    RMSE = {res['RMSE']:.4f} +/- {res['RMSE_sem']:.4f}  |  "
              f"R2 = {res['R2']:.4f} +/- {res['R2_sem']:.4f}  |  "
              f"pixels = {res['n_pixels']:,}  |  "
              f"folds = {res['n_valid_folds']}  |  "
              f"time = {elapsed:.1f}s")
    else:
        print(f"    SKIP: status={res['status']}  |  time = {elapsed:.1f}s")

    gc.collect()

# =============================================================================
# STEP 2 -- SUMMARISE RESULTS
# =============================================================================

print("\n" + "=" * 65)
print("RESULTS SUMMARY")
print("=" * 65)

df = pd.DataFrame(all_results)
df_ok = df[df["status"] == "ok"].copy()

if len(df_ok) == 0:
    print("ERROR: No valid block sizes produced results. Check data.")
    sys.exit(1)

print(df_ok[["block_size_m", "buffer_m", "n_inside_blocks",
             "RMSE", "RMSE_sem", "R2", "R2_sem",
             "n_pixels", "n_valid_folds"]].to_string(index=False))

# Save CSV
csv_path = OUT_DIR / "blockcv_sensitivity.csv"
df.to_csv(csv_path, index=False)
print(f"Saved: {csv_path}")

# =============================================================================
# STEP 3 -- PLOT ELBOW CURVE
# =============================================================================

print("\nPlotting elbow curve ...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))


def draw_size_guides(ax, x_km_all):
    """Thin dotted guide per tested size + a grey dotted line at REF_BLOCK_M."""
    for xi in x_km_all:
        ax.axvline(xi, color="gray", linestyle=":", linewidth=0.5, alpha=0.35, zorder=0)
    ax.axvline(REF_BLOCK_M / 1000.0, color="gray", linestyle=":",
               linewidth=1.8, alpha=0.95, zorder=4)
    ax.text(REF_BLOCK_M / 1000.0, 1.0, f" {REF_BLOCK_M / 1000:.0f} km ",
            transform=ax.get_xaxis_transform(), rotation=90,
            ha="right", va="top", fontsize=8, color="dimgray", zorder=6)
    ax.set_xticks(x_km_all)
    ax.set_xticklabels([f"{v:.2f}" for v in x_km_all],
                       rotation=45, ha="right", fontsize=8)
    span = x_km_all.max() - x_km_all.min()
    pad  = span * X_PAD_FRAC
    ax.set_xlim(x_km_all.min() - pad, x_km_all.max() + pad)


# --- Panel 1: RMSE vs Block Size ---
ax = axes[0]
x = df_ok["block_size_m"].values / 1000.0   # m -> km
x_all = np.array(BLOCK_SIZES_M, dtype=float) / 1000.0   # every tested size, incl. failures
y = df_ok["RMSE"].values
yerr = df_ok["RMSE_sem"].values

ax.errorbar(x, y, yerr=yerr, marker="o", markersize=9, linewidth=2.2,
            capsize=5, color="steelblue", ecolor="gray", alpha=0.85,
            markerfacecolor="steelblue", markeredgecolor="navy", zorder=5)

ax.set_xlabel("Block Size (km)", fontsize=12)
ax.set_ylabel("Mean CV RMSE (LST, degC)", fontsize=12)
ax.set_title("Spatial CV RMSE vs. Block Size", fontweight="bold", fontsize=13)
# Vertical guides + horizontal grid for readability
ax.grid(True, axis="y", alpha=0.3)
draw_size_guides(ax, x_all)

# --- Panel 2: R2 vs Block Size ---
ax2 = axes[1]
y2 = df_ok["R2"].values
y2err = df_ok["R2_sem"].values

ax2.errorbar(x, y2, yerr=y2err, marker="s", markersize=9, linewidth=2.2,
             capsize=5, color="darkorange", ecolor="gray", alpha=0.85,
             markerfacecolor="darkorange", markeredgecolor="brown", zorder=5)

ax2.set_xlabel("Block Size (km)", fontsize=12)
ax2.set_ylabel("Mean CV R2", fontsize=12)
ax2.set_title("Spatial CV R2 vs. Block Size", fontweight="bold", fontsize=13)
ax2.grid(True, axis="y", alpha=0.3)
draw_size_guides(ax2, x_all)

# Flag tested sizes that produced no result (too few fully-inside blocks)
missing_km = sorted(set(np.round(x_all, 2)) - set(np.round(x, 2)))
note = (f"  |  no data at {', '.join(f'{v:.1f}' for v in missing_km)} km "
        f"(too few fully-inside blocks)") if missing_km else ""

fig.suptitle(
    f"Block Size Sensitivity Analysis -- Spatial Cross-Validation\n"
    f"RF: n={RF_PARAMS['n_estimators']}, "
    f"max_features={RF_PARAMS['max_features']}, "
    f"min_samples_leaf={RF_PARAMS['min_samples_leaf']}  |  "
    f"Buffer = {BUFFER_FRAC*100:.0f}% of block size  |  "
    f"{N_FOLDS}-fold CV{note}",
    fontweight="bold", fontsize=12, y=1.02,
)
plt.tight_layout()

png_path = OUT_DIR / "blockcv_elbow.png"
fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {png_path}")

print("\nDone. Use the elbow/plateau block size in 04_CVblocks_TrainTestSplit.py.")
