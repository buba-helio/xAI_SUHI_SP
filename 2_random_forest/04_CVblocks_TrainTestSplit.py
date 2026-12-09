# -*- coding: utf-8 -*-
"""
04_CVblocks_TrainTestSplit.py — UHI São Paulo
=================================================
Spatial validation design. No model is fitted here — the script defines the
block grid, the fixed holdout and the CV folds, then checkpoints them for the
Random Forest scripts (05, 06, 06a).

Pipeline:
  0) Load rasters + boundary (everything warped to the LST grid)
  1) Build the block grid (BLOCK_SIZE_M) and classify blocks vs the SP boundary
  1b) Block-size comparison figure — cosmetic, does not affect the split
  2) Split the inside blocks 85/15 into a fixed train/test holdout
  3) 5-fold CV over the train blocks with a BUFFER_SIZE_M exclusion buffer
  4) Save checkpoint_step4.pkl

Block geometry is metric: block_size_px and buffer_px are derived from the
target raster's pixel size, so the design follows the grid resolution.

Outputs → outputs/2_random_forest/
  block_size_comparison.png
  train_test_split.png
  cv_folds.png
  checkpoint_step4.pkl   (with CANDIDATES embedded)

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import gc
import pickle
import time
from pathlib import Path

# ── Allow imports from project root ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Rectangle, Patch
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.features import rasterize as _rasterize
from rasterio.enums import Resampling
from scipy.ndimage import binary_dilation
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union
from shapely.prepared import prep
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    RASTER_FILES, TARGET, BOUNDARY_PATH, OUTPUT_DIR, LABELS,
    RESAMPLING_METHODS, SEED, WATER_MNDWI_THRESH, build_water_mask,
    PREDICTORS, NODATA_FILL,
)

np.random.seed(42)

#%%CANDIDATE FEATURE SETS — edit here to change model specification

CANDIDATES = {
    f"All_{len(PREDICTORS)}": PREDICTORS,
}

OUT_DIR = OUTPUT_DIR / "2_random_forest"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def save_and_show(path, dpi=DPI, bbox_inches=None):
    plt.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.show()
    plt.close()


def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


def compute_metrics(y_true, y_pred):
    return {
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
    }


#%% STEP 0 — LOAD RASTERS + BOUNDARY


all_features_needed = sorted(
    set(f for feats in CANDIDATES.values() for f in feats)
)
print(f"Features needed across all candidates: {all_features_needed}")

# ── Load LST first to establish reference grid ────────────────────────────
rasters, nodata_map = {}, {}
with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_transform = src.transform
    ref_crs       = src.crs
    ref_shape     = (src.height, src.width)
    rasters[TARGET]    = src.read(1).astype("float32")
    nodata_map[TARGET] = src.nodata
    meta               = src.meta.copy()
    bounds             = src.bounds

print(f"\nReference grid (LST):")
print(f"  Shape     : {ref_shape}")
print(f"  CRS       : {ref_crs}")
print(f"  Transform : {ref_transform}")

# ── Load all other rasters, warping to LST grid if needed ─────────────────
for name in all_features_needed:
    with rasterio.open(RASTER_FILES[name]) as src:
        aligned = (src.crs == ref_crs and
                   src.transform == ref_transform and
                   src.shape == ref_shape)
        if aligned:
            rasters[name]    = src.read(1).astype("float32")
            nodata_map[name] = src.nodata
            print(f"  {name:<22} aligned ✓")
        else:
            vrt_opts = dict(
                crs=ref_crs, transform=ref_transform,
                width=ref_shape[1], height=ref_shape[0],
                resampling=RESAMPLING_METHODS.get(name, Resampling.nearest)
            )
            with WarpedVRT(src, **vrt_opts) as vrt:
                rasters[name]    = vrt.read(1).astype("float32")
                nodata_map[name] = src.nodata
            print(f"  {name:<22} resampled ✓  ({src.width}×{src.height} → "
                  f"{ref_shape[1]}×{ref_shape[0]})")

    fill = NODATA_FILL.get(name)
    if fill is not None:
        arr      = rasters[name]
        invalid  = ~np.isfinite(arr)
        if nodata_map[name] is not None:
            invalid |= _is_nodata(arr, nodata_map[name])
        rasters[name]    = np.where(invalid, np.float32(fill), arr).astype("float32")
        nodata_map[name] = None
        print(f"  {name:<22} filled {int(invalid.sum()):,} invalid px → {fill}")

pixel_size_m  = abs(meta["transform"].a)
height, width = ref_shape
print(f"\nPixel size: {pixel_size_m:.2f} m")

# ── Mask water pixels (MNDWI > threshold) out of all loaded rasters ────────
water_mask = build_water_mask(ref_crs, ref_transform, ref_shape)
n_water = int(water_mask.sum())
for name in list(rasters.keys()):
    rasters[name][water_mask] = np.nan
print(f"Water mask: {n_water:,} pixels excluded "
      f"(MNDWI > {WATER_MNDWI_THRESH})")

# ── Load SP boundary + build mask ─────────────────────────────────────────
boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != ref_crs:
    boundary = boundary.to_crs(ref_crs)

boundary_union = unary_union(boundary.geometry)
boundary_prep  = prep(boundary_union)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=ref_shape, transform=ref_transform,
    fill=0, dtype="uint8", all_touched=False
).astype(bool)
print(f"SP mask: {sp_mask.sum():,} pixels ({sp_mask.mean()*100:.1f}% of raster)")


#%%  STEP 1 — SPATIAL BLOCK GRID + BUFFER ZONES

print("\n" + "="*65)
print("STEP 1 — Building spatial block grid with buffer zones")
print("="*65)

BLOCK_SIZE_M  = 3000   # block side in metres
BUFFER_SIZE_M = 900   # exclusion buffer in metres

block_size_px = int(round(BLOCK_SIZE_M / pixel_size_m))
buffer_px     = int(np.ceil(BUFFER_SIZE_M / pixel_size_m))
n_blocks_row  = int(np.ceil(height / block_size_px))
n_blocks_col  = int(np.ceil(width  / block_size_px))

print(f"Block size : {BLOCK_SIZE_M} m = {block_size_px} px")
print(f"Buffer     : {BUFFER_SIZE_M} m = {buffer_px} px")
print(f"Grid       : {n_blocks_row} × {n_blocks_col} blocks")

blocks = []
for br in range(n_blocks_row):
    for bc in range(n_blocks_col):
        x_min = bounds.left + bc * block_size_px * pixel_size_m
        x_max = bounds.left + (bc + 1) * block_size_px * pixel_size_m
        y_max = bounds.top  - br * block_size_px * pixel_size_m
        y_min = bounds.top  - (br + 1) * block_size_px * pixel_size_m
        geom  = shapely_box(x_min, y_min, x_max, y_max)

        inside  = boundary_prep.contains(geom)
        inter   = boundary_prep.intersects(geom)
        partial = inter and (not inside)
        outside = not inter

        blocks.append((br, bc, geom, inside, partial, outside))

blocks_gdf = gpd.GeoDataFrame(
    blocks,
    columns=["block_r", "block_c", "geometry", "inside", "partial", "outside"],
    crs=ref_crs
)

inside_blocks = set(zip(
    blocks_gdf.loc[blocks_gdf["inside"], "block_r"].astype(int),
    blocks_gdf.loc[blocks_gdf["inside"], "block_c"].astype(int)
))
partial_blocks = set(zip(
    blocks_gdf.loc[blocks_gdf["partial"], "block_r"].astype(int),
    blocks_gdf.loc[blocks_gdf["partial"], "block_c"].astype(int)
))

print(f"Inside blocks: {len(inside_blocks)} | "
      f"Partial: {len(partial_blocks)} | "
      f"Outside: {len(blocks) - len(inside_blocks) - len(partial_blocks)}")


#%% STEP 1b — BLOCK SIZE COMPARISON PANEL

print("\n" + "="*65)
print("STEP 1b — Block size comparison (1800 / 3000 / 4800 m)")
print("="*65)

COMPARISON_SIZES = [1800, 3000, 4800]

_bx = boundary.total_bounds
_pad = (_bx[2] - _bx[0]) * 0.06

fig_comp, axes_comp = plt.subplots(1, 3, figsize=(13, 5.5),
                                   gridspec_kw={"wspace": 0.02})

for axi, block_m in enumerate(COMPARISON_SIZES):
    ax = axes_comp[axi]
    bpx = int(round(block_m / pixel_size_m))
    nbr = int(np.ceil(height / bpx))
    nbc = int(np.ceil(width  / bpx))

    # Gather all inside blocks, then split 80/20
    inside_list = []
    partial_list = []
    block_geom_map = {}
    for br in range(nbr):
        for bc in range(nbc):
            x_min = bounds.left + bc * bpx * pixel_size_m
            x_max = bounds.left + (bc + 1) * bpx * pixel_size_m
            y_max = bounds.top  - br * bpx * pixel_size_m
            y_min = bounds.top  - (br + 1) * bpx * pixel_size_m
            geom = shapely_box(x_min, y_min, x_max, y_max)

            inside  = boundary_prep.contains(geom)
            inter   = boundary_prep.intersects(geom)
            partial = inter and (not inside)

            if inside:
                inside_list.append((br, bc, geom))
            elif partial:
                partial_list.append((br, bc, geom))

    tr_list, te_list = train_test_split(
        inside_list, test_size=0.15, random_state=42
    )
    train_set = {(r, c) for r, c, _ in tr_list}
    test_set  = {(r, c) for r, c, _ in te_list}

    for r, c, geom in inside_list:
        key = (r, c)
        if key in train_set:
            fc, al = "lightblue", 0.65
        else:
            fc, al = "coral", 0.75
        ax.add_patch(Rectangle(
            (geom.bounds[0], geom.bounds[1]),
            geom.bounds[2] - geom.bounds[0],
            geom.bounds[3] - geom.bounds[1],
            facecolor=fc, edgecolor="gray", alpha=al, linewidth=0.3))

    for r, c, geom in partial_list:
        ax.add_patch(Rectangle(
            (geom.bounds[0], geom.bounds[1]),
            geom.bounds[2] - geom.bounds[0],
            geom.bounds[3] - geom.bounds[1],
            facecolor="lightgray", edgecolor="gray",
            alpha=0.35, linewidth=0.3))

    boundary.plot(ax=ax, facecolor="none", edgecolor="red",
                  linewidth=2.0, zorder=10)
    ax.set_xlim(_bx[0] - _pad, _bx[2] + _pad)
    ax.set_ylim(_bx[1] - _pad, _bx[3] + _pad)
    ax.set_title(
        f"{block_m} m  ({len(tr_list)} train + {len(te_list)} test, "
        f"{len(partial_list)} partial)",
        fontweight="bold", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

# Shared legend
fig_comp.legend(handles=[
    Patch(facecolor="lightblue", alpha=0.65, edgecolor="gray",
          label="Train (85%)"),
    Patch(facecolor="coral",     alpha=0.75, edgecolor="gray",
          label="Test (15%)"),
    Patch(facecolor="lightgray", alpha=0.35, edgecolor="gray",
          label="Partial"),
    mlines.Line2D([], [], color="red", linewidth=2.0,
                  label="SP boundary"),
], loc="lower center", ncol=4, fontsize=8.5, frameon=True)

fig_comp.suptitle("Spatial Block Size Comparison — São Paulo",
                  fontweight="bold", fontsize=12, y=0.98)
plt.tight_layout(rect=[0, 0.06, 1, 0.93])
save_and_show(OUT_DIR / "block_size_comparison.png", dpi=300)


#%% # STEP 2 — VISUALISE BLOCK CLASSIFICATION + TRAIN/TEST SPLIT

print("\n" + "="*65)
print("STEP 2 — Train/test split by spatial blocks")
print("="*65)

_bx  = boundary.total_bounds
_pad = (_bx[2] - _bx[0]) * 0.06

# ── Single map: classification + train/test split ────────────────────────
inside_blocks_list = sorted(list(inside_blocks))
train_blocks_list, test_blocks_list = train_test_split(
    inside_blocks_list, test_size=0.15, random_state=42
)
train_blocks_set = set(train_blocks_list)
test_blocks_set  = set(test_blocks_list)

fig, ax = plt.subplots(figsize=(12, 12))
for _, row in blocks_gdf.iterrows():
    key  = (int(row["block_r"]), int(row["block_c"]))
    minx, miny, maxx, maxy = row.geometry.bounds
    if row["outside"]:
        continue
    elif row["partial"]:
        fc, al = "lightgray", 0.35
    elif key in train_blocks_set:
        fc, al = "lightblue", 0.65
    elif key in test_blocks_set:
        fc, al = "coral", 0.75
    else:
        fc, al = "lightgray", 0.25
    ax.add_patch(Rectangle((minx, miny), maxx-minx, maxy-miny,
                            facecolor=fc, edgecolor="gray", alpha=al, linewidth=0.4))

boundary.plot(ax=ax, facecolor="none", edgecolor="red", linewidth=2.5, zorder=10)
ax.set_xlim(_bx[0]-_pad, _bx[2]+_pad)
ax.set_ylim(_bx[1]-_pad, _bx[3]+_pad)
ax.legend(handles=[
    Patch(facecolor="lightblue", alpha=0.65, edgecolor="gray",
          label=f"Training ({len(train_blocks_list)} blocks)"),
    Patch(facecolor="coral",     alpha=0.75, edgecolor="gray",
          label=f"Test ({len(test_blocks_list)} blocks)"),
    Patch(facecolor="lightgray", alpha=0.35, edgecolor="gray",
          label="Partial blocks\n(outside SP — excluded)"),
    mlines.Line2D([], [], color="red", linewidth=2.5,
                  label="São Paulo\nmunicipal boundary"),
], loc="upper right", fontsize=9, handlelength=1.5,
   borderpad=0.6, labelspacing=0.5, handletextpad=0.5)
ax.set_title(
    f"Spatial train/test split — {BLOCK_SIZE_M} m blocks (85/15)",
    fontweight="bold"
)
ax.grid(True, alpha=0.2)
plt.tight_layout()
save_and_show(OUT_DIR / "train_test_split.png")


#%% STEP 3 — 5-FOLD SPATIAL CV WITH BUFFER EXCLUSION

print("\n" + "="*65)
print("STEP 3 — Spatial cross-validation with buffer exclusion zone")
print("="*65)

N_FOLDS = 5

def get_fold_splits(all_features, sp_mask, rasters, nodata_map):
    """Build X, y, coords for inside-block pixels only."""
    valid_mask = np.ones(rasters[TARGET].shape, dtype=bool)
    for name, arr in rasters.items():
        valid_mask &= ~np.isnan(arr)
        valid_mask &= ~_is_nodata(arr, nodata_map.get(name))
    master_mask = valid_mask & sp_mask

    rows_px, cols_px = np.where(master_mask)
    block_r_px = rows_px // block_size_px
    block_c_px = cols_px // block_size_px
    in_inside   = np.array(
        [(int(r), int(c)) in inside_blocks
         for r, c in zip(block_r_px, block_c_px)], dtype=bool
    )
    rows_px = rows_px[in_inside]
    cols_px = cols_px[in_inside]

    X_all      = np.column_stack([rasters[n][rows_px, cols_px]
                                   for n in all_features]).astype("float32")
    y_all      = rasters[TARGET][rows_px, cols_px].astype("float32")
    coords_all = np.column_stack([rows_px, cols_px]).astype("int32")
    return X_all, y_all, coords_all


print("Building fold splits...")
_feat_union = all_features_needed
X_fold_base, y_fold_base, coords_fold_base = get_fold_splits(
    _feat_union, sp_mask, rasters, nodata_map
)

br_base = coords_fold_base[:, 0] // block_size_px
bc_base = coords_fold_base[:, 1] // block_size_px

in_train          = np.array(
    [(int(r), int(c)) in train_blocks_set for r, c in zip(br_base, bc_base)],
    dtype=bool
)
coords_train_base = coords_fold_base[in_train]
br_tr             = coords_train_base[:, 0] // block_size_px
bc_tr             = coords_train_base[:, 1] // block_size_px
train_blocks_unique = np.unique(np.column_stack([br_tr, bc_tr]), axis=0)

r0 = coords_train_base[:, 0].min()
c0 = coords_train_base[:, 1].min()
H  = int(coords_train_base[:, 0].max() - r0 + 1)
W  = int(coords_train_base[:, 1].max() - c0 + 1)

kf        = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
fold_data = {}

for fold, (_, val_block_idx) in enumerate(kf.split(train_blocks_unique), start=1):
    val_blocks_set_fold = set(map(tuple, train_blocks_unique[val_block_idx]))
    val_mask = np.array(
        [(int(r), int(c)) in val_blocks_set_fold for r, c in zip(br_tr, bc_tr)],
        dtype=bool
    )
    val_idx = np.where(val_mask)[0]

    r_loc = (coords_train_base[:, 0] - r0).astype(int)
    c_loc = (coords_train_base[:, 1] - c0).astype(int)

    val_grid = np.zeros((H, W), dtype=bool)
    val_grid[r_loc[val_idx], c_loc[val_idx]] = True

    # ── Chebyshev buffer: square structuring element ─────────────────────
    struct   = np.ones((2*buffer_px+1, 2*buffer_px+1), dtype=bool)
    buf_grid = binary_dilation(val_grid, structure=struct)

    in_buffer   = buf_grid[r_loc, c_loc]
    buffer_only = in_buffer & ~val_mask
    train_fold  = ~val_mask & ~in_buffer

    # Visual outline with square corners (Chebyshev = mitre join)
    val_geoms = [
        row.geometry for _, row in blocks_gdf.iterrows()
        if (int(row["block_r"]), int(row["block_c"])) in val_blocks_set_fold
    ]
    buffer_outline = (
        unary_union(val_geoms).buffer(
            BUFFER_SIZE_M,
            cap_style=3,        # square corners
            join_style=2,       # mitre joins (no rounding)
            mitre_limit=BUFFER_SIZE_M * 100
        ) if val_geoms else None
    )

    n_train  = int(train_fold.sum())
    n_buf    = int(buffer_only.sum())
    n_val    = int(val_mask.sum())
    n_total  = n_train + n_buf + n_val

    fold_data[fold] = {
        "val_blocks_set":    val_blocks_set_fold,
        "train_blocks_used": set(zip(br_tr[train_fold], bc_tr[train_fold])),
        "n_train":           n_train,
        "n_buffer":          n_buf,
        "n_val":             n_val,
        "n_total":           n_total,
        "buffer_outline":    buffer_outline,
    }
    print(f"  Fold {fold} | train={n_train:,} ({n_train/n_total*100:.1f}%)  "
          f"buffer={n_buf:,} ({n_buf/n_total*100:.1f}%)  "
          f"val={n_val:,} ({n_val/n_total*100:.1f}%)")

del X_fold_base, y_fold_base, coords_fold_base, coords_train_base
gc.collect()

#%% ── 5-fold map in horizontal layout ─────────────────────────────────
COL = {
    "train":  ("lightblue", 0.65),
    "val":    ("orange",    0.75),
    "test":   ("crimson",   0.75),
    "out":    ("lightgray", 0.15),
    "buffer": ("lightgray", 0.25),
}

fig, axes = plt.subplots(1, N_FOLDS, figsize=(9.72, 4), constrained_layout=True)

for fold, fd in fold_data.items():
    ax = axes[fold - 1]

    for _, row in blocks_gdf.iterrows():
        minx, miny, maxx, maxy = row.geometry.bounds
        key = (int(row["block_r"]), int(row["block_c"]))
        if row["outside"]:
            fc, al = COL["out"]
        elif key in test_blocks_set:
            fc, al = COL["test"]
        elif key in fd["val_blocks_set"]:
            fc, al = COL["val"]
        elif key in fd["train_blocks_used"]:
            fc, al = COL["train"]
        else:
            fc, al = COL["buffer"]
        ax.add_patch(Rectangle((minx, miny), maxx-minx, maxy-miny,
                                facecolor=fc, edgecolor="gray",
                                alpha=al, linewidth=0.3))

    if fd["buffer_outline"] is not None:
        gpd.GeoSeries([fd["buffer_outline"]]).plot(
            ax=ax, facecolor="none", edgecolor="darkgoldenrod",
            linewidth=1.2, linestyle="-.", zorder=11
        )

    boundary.plot(ax=ax, facecolor="none", edgecolor="red",
                  linewidth=1.5, zorder=12)

    ax.set_xlim(_bx[0]-_pad, _bx[2]+_pad)
    ax.set_ylim(_bx[1]-_pad, _bx[3]+_pad)
    ax.set_xticks([]); ax.set_yticks([])

    n_tr  = fd["n_train"];  n_bu = fd["n_buffer"]
    n_va  = fd["n_val"];    n_to = fd["n_total"]
    n_te  = int((~in_train).sum())  # holdout test pixels
    ax.set_title(f"Fold {fold}", fontweight="bold", fontsize=9)
    ax.text(
        0.02, -0.02,
        f"Training: {n_tr:,} px ({n_tr/n_to*100:.1f}%)\n"
        f"Buffer:   {n_bu:,} px ({n_bu/n_to*100:.1f}%)\n"
        f"Val:      {n_va:,} px ({n_va/n_to*100:.1f}%)\n"
        f"Test:     {n_te:,} px",
        transform=ax.transAxes,
        fontsize=7.5,
        verticalalignment="top",
        horizontalalignment="left",
        fontfamily="monospace"
    )

# Global legend below maps
fig.legend(handles=[
    Patch(facecolor=COL["train"][0], alpha=COL["train"][1],
          edgecolor="gray", label="Train (this fold)"),
    Patch(facecolor=COL["val"][0],   alpha=COL["val"][1],
          edgecolor="gray", label="Validation (this fold)"),
    Patch(facecolor=COL["test"][0],  alpha=COL["test"][1],
          edgecolor="gray", label="Holdout test (fixed)"),
    mlines.Line2D([], [], color="darkgoldenrod", linewidth=1.5,
                  linestyle="-.",
                  label=f"Buffer exclusion ({BUFFER_SIZE_M} m, Chebyshev)"),
    mlines.Line2D([], [], color="red", linewidth=2,
                  label="São Paulo municipality"),
], loc="lower center", ncol=5, fontsize=7.5, frameon=True,
   bbox_to_anchor=(0.5, -0.05))

plt.suptitle(
    f"Spatial cross-validation — {N_FOLDS} folds with {BUFFER_SIZE_M} m buffer exclusion",
    fontweight="bold", fontsize=11, y=0.96
)
save_and_show(OUT_DIR / "cv_folds.png", bbox_inches="tight")

#%% CHECKPOINT — save state after Step 3
# Allows running 03_shap_global.py in a separate session without reprocessing

import pickle

checkpoint = {
    # Rasters and metadata
    "rasters":          rasters,
    "nodata_map":       nodata_map,
    "meta":             meta,
    "bounds":           bounds,
    "pixel_size_m":     pixel_size_m,
    "height":           height,
    "width":            width,
    "ref_crs":          ref_crs,
    "ref_transform":    ref_transform,
    # SP mask
    "sp_mask":          sp_mask,
    # Water mask
    "water_mask":       water_mask,
    "n_water":          n_water,
    # Blocks
    "blocks_gdf":       blocks_gdf,
    "inside_blocks":    inside_blocks,
    "partial_blocks":   partial_blocks,
    "block_size_px":    block_size_px,
    "buffer_px":        buffer_px,
    # Train/test splits
    "train_blocks_set": train_blocks_set,
    "test_blocks_set":  test_blocks_set,
    "train_blocks_list":train_blocks_list,
    "test_blocks_list": test_blocks_list,
    # Candidates
    "CANDIDATES":       CANDIDATES,
    "all_features_needed": all_features_needed,
    # Parameters
    "BLOCK_SIZE_M":     BLOCK_SIZE_M,
    "BUFFER_SIZE_M":    BUFFER_SIZE_M,
    "fold_data": {
        fold: {
            "val_blocks_set":    fd["val_blocks_set"],
            "train_blocks_used": fd["train_blocks_used"],
            "n_train":           fd["n_train"],
            "n_buffer":          fd["n_buffer"],
            "n_val":             fd["n_val"],
            }
        for fold, fd in fold_data.items()
    },
}

checkpoint_path = OUT_DIR / "checkpoint_step4.pkl"
with open(checkpoint_path, "wb") as f:
    pickle.dump(checkpoint, f)
print(f"\nCheckpoint saved: {checkpoint_path}")
print("Next step → 05_rf_hyperparameter_tuning.py.")