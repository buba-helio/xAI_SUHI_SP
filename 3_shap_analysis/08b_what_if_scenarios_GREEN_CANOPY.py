# -*- coding: utf-8 -*-
"""
08b_what_if_scenarios_GREEN_CANOPY.py — Tree-cover scenario (urban SP)
===================================================================
What-if: every urban pixel whose tree canopy cover is below CANOPY_TARGET %
is raised to exactly that value (nothing else changes) and the AllPredictors RF is
re-run on those values. 

Pipeline:
  1) Load checkpoint (script 04) + trained RF (script 06)
  2) Urban mask (PDE 2014 ∩ municipality), same urban mask as 07_shap_field.py
  3) Baseline prediction with the observed feature values
  4) Scenario: TreeCanopyCover → CANOPY_TARGET % where it is below it;
     NonTreeVegCover is capped so tree + non-tree ≤ 100% (physically possible)
  5) Predict again → ΔLST = scenario − baseline
  6) Report ΔLST both on the affected pixels and as the change of the mean
     urban LST for the whole urban São Paulo area (non-affected px = 0)

Output → outputs/3_shap_analysis/What if scenarios/
  tree_below_<T>pct_urbano_AllPredictors.tif     1 = canopy < T%, 0 = not affected
  whatif_tree<T>_delta_LST_urbano_...tif    ΔLST (°C) = scenario − baseline
  whatif_tree<T>_LST_urbano_...tif          LST predicted under the scenario
  whatif_tree<T>_panels_...png              the three products side by side

<T> follows the CANOPY_TARGET parameter (files and titles update with it).

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import gc
import pickle
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize as _rasterize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib import cm

from config import (RASTER_FILES, OUTPUT_DIR, TARGET, BOUNDARY_PATH,
    MODEL_NAME,
                    ZONING_PATH)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

CANOPY_TARGET  = 15.0        # % tree cover in the scenario
CANOPY_FEATURE = "TreeCanopyCover"
NONTREE_FEATURE = "NonTreeVegCover"
NODATA         = -9999.0

CANOPY_TXT = f"{CANOPY_TARGET:g}"
CANOPY_TAG = CANOPY_TXT.replace(".", "p")

# Fixed ΔLST colour range — the same as 08c, so that the two scenarios are
# comparable. Zero sits at the centre of the colormap (white = no change).
DELTA_VMIN = -8.0
DELTA_VMAX =  2.0

RF_DIR      = OUTPUT_DIR / "2_random_forest"
SHAP_DIR    = OUTPUT_DIR / "3_shap_analysis"
OUT_DIR     = SHAP_DIR / "What if scenarios"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "="*68)
print(f"08b — WHAT-IF — TREE COVER → {CANOPY_TXT}% ({MODEL_NAME})")
print("="*68)
print(f"\n  Scenario      : {CANOPY_FEATURE} < {CANOPY_TXT}%  →  "
      f"{CANOPY_TXT}%")
print(f"  Output        : {OUT_DIR}")


# =============================================================================
#%% 2) CHECKPOINT + MODEL
# =============================================================================

print("\nLoading checkpoint (script 04) ...")
t0 = time.time()
CHECKPOINT_PATH = RF_DIR / "checkpoint_step4.pkl"
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"{CHECKPOINT_PATH} not found — run "
                            "04_CVblocks_TrainTestSplit.py first.")
with open(CHECKPOINT_PATH, "rb") as f:
    ck = pickle.load(f)

sp_mask       = ck["sp_mask"]
ref_crs       = ck["ref_crs"]
ref_transform = ck["ref_transform"]
height        = ck["height"]
width         = ck["width"]
rasters       = ck["rasters"]
del ck
gc.collect()
print(f"  {height}×{width} px @ {abs(ref_transform.a):.0f} m  |  {ref_crs}"
      f"  ({time.time() - t0:.0f}s)")

print(f"\nLoading model {MODEL_NAME} ...")
MODEL_DIR = RF_DIR / MODEL_NAME
with open(MODEL_DIR / "rf_model.pkl", "rb") as f:
    rf_model = pickle.load(f)
with open(MODEL_DIR / "pixel_arrays.pkl", "rb") as f:
    feature_names = pickle.load(f)["feature_names"]

for name in (CANOPY_FEATURE, NONTREE_FEATURE):
    if name not in feature_names:
        raise KeyError(f"{name} is not a model feature: {feature_names}")
CANOPY_IDX  = feature_names.index(CANOPY_FEATURE)
NONTREE_IDX = feature_names.index(NONTREE_FEATURE)

# Out-of-sample error, to give the predicted ΔLST a scale
rmse_txt = "n/a"
if (MODEL_DIR / "cv_results.csv").exists():
    cv = pd.read_csv(MODEL_DIR / "cv_results.csv")
    rmse_txt = f"{cv['RMSE'].mean():.2f} °C (mean spatial CV)"

print(f"  Features      : {feature_names}")
print(f"  Model RMSE    : {rmse_txt}")


# =============================================================================
#%% 3) URBAN MASK (PDE 2014 ∩ MUNICIPALITY)
# =============================================================================

print("\nBuilding urban mask (PDE 2014) ...")
zoning = gpd.read_file(ZONING_PATH)
if zoning.crs != ref_crs:
    zoning = zoning.to_crs(ref_crs)
urban_zones = zoning[zoning["nm_perimetro_divisao_pde"] == "Zona Urbana"]

urban_mask = _rasterize(
    [(geom, 1) for geom in urban_zones.geometry],
    out_shape=(height, width), transform=ref_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)
urbano_mask = urban_mask & sp_mask
del urban_mask, zoning
gc.collect()

ur_rows, ur_cols = np.where(urbano_mask)
n_urban = len(ur_rows)
print(f"  Pixels in urban zone: {n_urban:,}")


# =============================================================================
#%% 4) FEATURES + BASELINE PREDICTION
# =============================================================================

print("\nExtracting features ...")
raster_arrays = {f: rasters[f].astype("float32") for f in feature_names}
del rasters
gc.collect()

X = np.column_stack([raster_arrays[f][ur_rows, ur_cols] for f in feature_names])
del raster_arrays
gc.collect()

# Rows with NaN (water/nodata already masked in 04) or invalid LST are dropped
ok = np.isfinite(X).all(axis=1)

with rasterio.open(RASTER_FILES[TARGET]) as src:
    lst_raster = src.read(1).astype("float32")
lst_obs = lst_raster[ur_rows, ur_cols]
ok &= np.isfinite(lst_obs)
del lst_raster
gc.collect()

n_drop = int((~ok).sum())
if n_drop:
    print(f"  Dropping {n_drop:,} pixels with NaN features/LST")
    X = X[ok]
    ur_rows, ur_cols = ur_rows[ok], ur_cols[ok]
    lst_obs = lst_obs[ok]

n_pixels = len(X)
print(f"  Valid urban pixels: {n_pixels:,}")

print(f"\nPredicting baseline ({n_pixels:,} px × {len(feature_names)} features) ...")
t0 = time.time()
pred_base = rf_model.predict(X).astype("float32")
print(f"  done in {time.time() - t0:.0f}s  |  mean = {pred_base.mean():.2f} °C")


# =============================================================================
#%% 5) SCENARIO — CANOPY → CANOPY_TARGET
# =============================================================================

canopy = X[:, CANOPY_IDX]
below = canopy < CANOPY_TARGET
n_below = int(below.sum())

print(f"\nScenario: canopy < {CANOPY_TXT}% in {n_below:,} px "
      f"({n_below / n_pixels * 100:.1f}%)")
if n_below == 0:
    raise RuntimeError("No pixel below the canopy threshold — nothing to do.")

X_sce = X.copy()
X_sce[below, CANOPY_IDX] = np.float32(CANOPY_TARGET)

# Keep tree + non-tree ≤ 100%: non-tree is only reduced when it would exceed 100
cover_after = CANOPY_TARGET + X_sce[below, NONTREE_IDX]
n_capped = int((cover_after > 100.0).sum())
if n_capped:
    X_sce[below, NONTREE_IDX] = np.minimum(X_sce[below, NONTREE_IDX],
                                           np.float32(100.0 - CANOPY_TARGET))
    print(f"  NonTreeVegCover capped on {n_capped:,} px to keep cover ≤ 100%")

t0 = time.time()
pred_sce = rf_model.predict(X_sce).astype("float32")
delta = pred_sce - pred_base
del X, X_sce
gc.collect()
print(f"  Scenario predicted in {time.time() - t0:.0f}s")


# =============================================================================
#%% 6) STATISTICS
# =============================================================================

d_mask = delta[below]
print("\n" + "-"*68)
print("ΔLST (°C) — scenario − baseline")
print("-"*68)
print(f"  Pixels changed            : {n_below:,} ({n_below / n_pixels * 100:.1f}%)")
print(f"  Current canopy (< {CANOPY_TXT}%)    : median {np.median(canopy[below]):.1f}% | "
      f"mean {canopy[below].mean():.1f}% | "
      f"mean gain {CANOPY_TARGET - canopy[below].mean():+.1f} p.p.")
print(f"  ΔLST on changed px        : mean {d_mask.mean():+.3f} | "
      f"median {np.median(d_mask):+.3f} °C")
print(f"  ΔLST min / max            : {d_mask.min():+.3f} / {d_mask.max():+.3f} °C")
print(f"  ΔLST P10 / P90            : "
      f"{np.percentile(d_mask, 10):+.3f} / {np.percentile(d_mask, 90):+.3f} °C")
print(f"  Esfriam / aquecem / igual : {int((d_mask < 0).sum()):,} / "
      f"{int((d_mask > 0).sum()):,} / {int((d_mask == 0).sum()):,}")
print(f"  Predicted LST baseline    : {pred_base[below].mean():.2f} °C  →  "
      f"scenario {pred_sce[below].mean():.2f} °C")

# Effect on the whole urban area: unaffected pixels have ΔLST = 0, so the
# mean over all n_pixels is the mean ΔLST of urban São Paulo (pixel-weighted).
d_urb = delta  # ΔLST on every valid urban pixel (0 where unaffected)
lst_base_urb = pred_base.mean()
lst_sce_urb = pred_sce.mean()
delta_urb = d_urb.mean()
print("\n" + "-"*68)
print(f"URBAN AREA MEAN OF SÃO PAULO ({n_pixels:,} px)")
print("-"*68)
print(f"  Mean ΔLST (all px)        : {delta_urb:+.3f} °C")
print(f"  Predicted LST baseline    : {lst_base_urb:.2f} °C  →  "
      f"scenario {lst_sce_urb:.2f} °C  "
      f"({delta_urb / lst_base_urb * 100:+.2f}%)")
print(f"  Observed LST (mean)       : {lst_obs.mean():.2f} °C")
share = delta_urb / d_mask.mean() * 100 if d_mask.mean() else float("nan")
print(f"  Relative effect           : {delta_urb:+.3f} °C over the urban area "
      f"vs {d_mask.mean():+.3f} °C over the {n_below:,} changed px "
      f"({share:.1f}% of the local effect)")
print(f"\n  Context: model RMSE = {rmse_txt}; "
      "ΔLST is the difference between two predictions of the same model, "
      "so the model's systematic error cancels out.")


# =============================================================================
#%% 7) EXPORTAR TIFs
# =============================================================================

print("\n" + "-"*68)
print("Exportando TIFs")
print("-"*68)

with rasterio.open(RASTER_FILES[TARGET]) as src:
    prof = src.meta.copy()
prof.update(driver="GTiff", count=1, dtype="float32", nodata=NODATA,
            compress="deflate", predictor=3)


def write_tif(name, values, description, tags=None):
    arr = np.full((height, width), NODATA, dtype="float32")
    arr[ur_rows, ur_cols] = values
    path = OUT_DIR / name
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr, 1)
        dst.set_band_description(1, description)
        if tags:
            dst.update_tags(**tags)
    print(f"  {name}")
    del arr
    gc.collect()


write_tif(
    f"tree_below_{CANOPY_TAG}pct_urbano_{MODEL_NAME}.tif",
    below.astype("float32"),
    f"1 = tree canopy < {CANOPY_TXT}% (scenario area), 0 = not affected",
    {"threshold_pct": f"{CANOPY_TARGET:.1f}", "classes": "1=below, 0=not affected"},
)
write_tif(
    f"whatif_tree{CANOPY_TAG}_delta_LST_urbano_{MODEL_NAME}.tif",
    delta,
    "Delta LST (degC) = scenario - baseline prediction",
    {"canopy_target_pct": f"{CANOPY_TARGET:.1f}",
     "n_pixels_changed": f"{n_below}"},
)
write_tif(
    f"whatif_tree{CANOPY_TAG}_LST_urbano_{MODEL_NAME}.tif",
    pred_sce,
    f"Predicted LST (degC) under the {CANOPY_TXT}% tree-cover scenario",
    {"canopy_target_pct": f"{CANOPY_TARGET:.1f}"},
)


# =============================================================================
#%% 8) FIGURE — 3 PANELS
# =============================================================================

print("\nPlotting the three products ...")

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != ref_crs:
    boundary = boundary.to_crs(ref_crs)
urban_plot = gpd.read_file(ZONING_PATH)
if urban_plot.crs != ref_crs:
    urban_plot = urban_plot.to_crs(ref_crs)
urban_plot = urban_plot[urban_plot["nm_perimetro_divisao_pde"] == "Zona Urbana"]


def full(kind):
    """Raster do produto em grid completo, NaN fora do escopo urbano."""
    arr = np.full((height, width), np.nan, dtype="float32")
    if kind == "mask":
        arr[ur_rows, ur_cols] = below.astype("float32")
    elif kind == "delta":
        arr[ur_rows, ur_cols] = delta
    else:
        arr[ur_rows, ur_cols] = pred_sce
    return np.ma.masked_invalid(arr)


left, top = ref_transform.c, ref_transform.f
right, bottom = left + width * ref_transform.a, top + height * ref_transform.e
extent = (left, right, bottom, top)

panels = [
    ("mask", f"Tree canopy < {CANOPY_TXT}% (scenario area)",
     ListedColormap(["#d9d9d9", "#1b9e77"]),
     Normalize(vmin=0, vmax=1), ""),
    ("delta", "ΔLST: scenario - baseline (°C)",
     cm.RdBu_r, TwoSlopeNorm(vmin=DELTA_VMIN, vcenter=0.0, vmax=DELTA_VMAX),
     f"blue = cooling / red = warming  ({DELTA_VMIN:g} to {DELTA_VMAX:+g} °C, "
     "same scale in 08c)"),
    ("lst", "LST predicted under the scenario (°C)",
     cm.jet, Normalize(vmin=20.0, vmax=50.0), "°C"),
]

# Extent: the whole municipality (nothing is cropped) or only the urban zone.
CROP_TO = "municipality"      # "municipality" | "urban"

if CROP_TO == "urban":
    bx0, by0, bx1, by1 = urban_plot.total_bounds
else:
    bx0, by0, bx1, by1 = boundary.total_bounds
pad = 0.02 * max(bx1 - bx0, by1 - by0)
xlim = (bx0 - pad, bx1 + pad)
ylim = (by0 - pad, by1 + pad)

# Figure size derived from the map aspect ratio → no white bands
map_aspect = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])   # height / width
PANEL_W   = 5.6                      # inches per panel (map width)
EXTRA_H   = 1.5                      # title + horizontal colorbar
fig_w = 3 * PANEL_W
fig_h = PANEL_W * map_aspect + EXTRA_H

fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h),
                         layout="constrained")
for ax, (kind, title, cmap_, norm_, cbar_label) in zip(axes, panels):
    im = ax.imshow(full(kind), cmap=cmap_, norm=norm_, extent=extent,
                   interpolation="nearest")
    boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.7, zorder=5)
    urban_plot.boundary.plot(ax=ax, edgecolor="#333333", linewidth=0.6,
                             linestyle="--", zorder=5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.02,
                        fraction=0.05, shrink=0.9)
    cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    if kind == "mask":
        cbar.set_ticks([0.25, 0.75])
        cbar.set_ticklabels(["not affected", f"raised to {CANOPY_TXT}%"])

png = OUT_DIR / f"whatif_tree{CANOPY_TAG}_panels_{MODEL_NAME}.png"
fig.savefig(png, dpi=160, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print(f"  {png.name}")


# =============================================================================
#%% RESUMO
# =============================================================================

print("\n" + "="*68)
print("SUMMARY — 08b_what_if_scenarios_GREEN_CANOPY.py")
print("="*68)
print(f"  Urban pixels          : {n_pixels:,}")
print(f"  Pixels below {CANOPY_TXT}% canopy : {n_below:,} "
      f"({n_below / n_pixels * 100:.1f}%)")
print(f"  Mean ΔLST (affected)  : {d_mask.mean():+.3f} °C")
print(f"  Mean ΔLST (urban SP)  : {delta_urb:+.3f} °C  "
      f"(all {n_pixels:,} urban px)")
print(f"  Mean LST baseline     : {pred_base[below].mean():.2f} °C  →  "
      f"scenario {pred_sce[below].mean():.2f} °C  (affected px)")
print(f"  Mean LST urban SP     : {lst_base_urb:.2f} °C  →  "
      f"scenario {lst_sce_urb:.2f} °C")
print(f"  Exported to           : {OUT_DIR}")
for p in sorted(OUT_DIR.glob(f"*{MODEL_NAME}*")):
    print(f"    {p.name}")
print("="*68 + "\n")
