# -*- coding: utf-8 -*-
"""
08d_what_if_scenarios_HEIGHT_CAP.py — Urban morphology scenario, height cap (SP)
================================================================================
What-if on the built environment: every urban pixel with built-up surface
has its building height doubled (× HEIGHT_FACTOR)
and then clipped at HEIGHT_CAP_M metres — i.e.
new height = min(observed height × 2, 30 m) . The AllPredictors RF is re-run
on those values, giving a "de-seal + verticalise up to 30 m" scenario.

Pipeline:
  1) Load checkpoint (script 04) + trained RF (script 06)
  2) Urban mask (PDE 2014 ∩ municipality), same urban mask as 07_shap_field.py
  3) Baseline prediction with the observed feature values
  4) Scenario: BuiltUpSurface > T% → BuiltUpSurface ÷ d,
     BuildUpHeight → min(height × f, cap)
  5) Predict again → ΔLST = scenario − baseline
  6) Report ΔLST both on the affected pixels and as the change of the mean
     urban LST for the whole urban São Paulo area (non-affected px = 0)

Output → outputs/3_shap_analysis/What if scenarios/
  builtup_above_<T>pct_urbano_AllPredictors.tif    1 = built-up > T%, 0 = not affected
  whatif_<tag>_delta_LST_urbano_...tif        ΔLST (°C) = scenario − baseline
  whatif_<tag>_LST_urbano_...tif              LST predicted under the scenario
  whatif_<tag>_panels_...png                  the three products side by side

<T>, <tag> and the cap follow the parameters above (files and titles update
with them).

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

BUILTUP_THRESHOLD = 1.0       # % BuiltUpSurface above which the pixel is included
BUILTUP_DIVISOR   = 1.0        # built-up area ÷ divisor
BUILTUP_FEATURE   = "BuiltUpSurface"
HEIGHT_FEATURE    = "BuildUpHeight"
NODATA            = -9999.0

# Capped verticalisation: height × HEIGHT_FACTOR, but no pixel may
# exceed HEIGHT_CAP_M metres → new = min(height × factor, cap).
HEIGHT_FACTOR = 2.0
HEIGHT_CAP_M  = 30.0

# The parameters feed file names and titles: changing the threshold, the
# divisor, the factor or the cap never leaves a stale "35" or "x2" in the artefacts.
THR_TXT = f"{BUILTUP_THRESHOLD:g}"
THR_TAG = THR_TXT.replace(".", "p")
HEIGHT_TXT = f"×{HEIGHT_FACTOR:g} (max {HEIGHT_CAP_M:g} m)"
HEIGHT_TAG = f"hx{HEIGHT_FACTOR:g}cap{HEIGHT_CAP_M:g}"

SCEN_TAG = f"bu{THR_TAG}_div{BUILTUP_DIVISOR:g}_{HEIGHT_TAG}"
SCEN_TXT = (f"built-up > {THR_TXT}% → ÷{BUILTUP_DIVISOR:g} area, "
            f"{HEIGHT_TXT} height")

# Fixed ΔLST colour range — the same as 08b/08c, so that the scenarios are
# comparable. Zero sits at the centre of the colormap (white = no change).
DELTA_VMIN = -8.0
DELTA_VMAX =  2.0

RF_DIR   = OUTPUT_DIR / "2_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"
OUT_DIR  = SHAP_DIR / "What if scenarios"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "="*68)
print(f"08d — WHAT-IF — URBAN MORPHOLOGY (HEIGHT CAP) — {SCEN_TXT} ({MODEL_NAME})")
print("="*68)
print(f"\n  Scenario      : {SCEN_TXT}")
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

for name in (BUILTUP_FEATURE, HEIGHT_FEATURE):
    if name not in feature_names:
        raise KeyError(f"{name} is not a model feature: {feature_names}")
BUILTUP_IDX = feature_names.index(BUILTUP_FEATURE)
HEIGHT_IDX  = feature_names.index(HEIGHT_FEATURE)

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
print(f"  Pixels in urban zone: {len(ur_rows):,}")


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
#%% 5) SCENARIO — BUILT-UP ÷ DIVISOR, HEIGHT × FACTOR WITH CAP
# =============================================================================

builtup = X[:, BUILTUP_IDX]
height0 = X[:, HEIGHT_IDX]
above = builtup > BUILTUP_THRESHOLD
n_above = int(above.sum())

print(f"\nScenario: built-up > {THR_TXT}% in {n_above:,} px "
      f"({n_above / n_pixels * 100:.1f}%)")
if n_above == 0:
    raise RuntimeError("No pixel above the built-up threshold — nothing to do.")

# Height multiplied, but never above the cap (new = min(height × factor, cap)).
height_dbl = height0[above] * HEIGHT_FACTOR
height_new = np.minimum(height_dbl, HEIGHT_CAP_M)
n_capped = int((height_dbl > HEIGHT_CAP_M).sum())

X_sce = X.copy()
X_sce[above, BUILTUP_IDX] = (builtup[above] / BUILTUP_DIVISOR).astype("float32")
X_sce[above, HEIGHT_IDX] = height_new.astype("float32")

t0 = time.time()
pred_sce = rf_model.predict(X_sce).astype("float32")
delta = pred_sce - pred_base
del X, X_sce
gc.collect()
print(f"  Scenario predicted in {time.time() - t0:.0f}s")


# =============================================================================
#%% 6) STATISTICS
# =============================================================================

d_mask = delta[above]
print("\n" + "-"*68)
print("ΔLST (°C) — scenario − baseline")
print("-"*68)
print(f"  Pixels changed            : {n_above:,} "
      f"({n_above / n_pixels * 100:.1f}%)")
print(f"  Built-up before           : mean {builtup[above].mean():.1f}% | "
      f"median {np.median(builtup[above]):.1f}%")
print(f"  Built-up after            : mean "
      f"{(builtup[above] / BUILTUP_DIVISOR).mean():.1f}%")
print(f"  Height before             : mean {height0[above].mean():.1f} m | "
      f"median {np.median(height0[above]):.1f} m")
print(f"  Height after              : mean {height_new.mean():.1f} m | "
      f"max {height_new.max():.1f} m (cap {HEIGHT_CAP_M:g} m)")
print(f"  Pixels capped by the limit: {n_capped:,} "
      f"({n_capped / n_above * 100:.1f}%)")
print(f"  ΔLST on changed px        : mean {d_mask.mean():+.3f} | "
      f"median {np.median(d_mask):+.3f} °C")
print(f"  ΔLST min / max            : {d_mask.min():+.3f} / {d_mask.max():+.3f} °C")
print(f"  ΔLST P10 / P90            : "
      f"{np.percentile(d_mask, 10):+.3f} / {np.percentile(d_mask, 90):+.3f} °C")
print(f"  Esfriam / aquecem / igual : {int((d_mask < 0).sum()):,} / "
      f"{int((d_mask > 0).sum()):,} / {int((d_mask == 0).sum()):,}")
print(f"  Predicted LST baseline    : {pred_base[above].mean():.2f} °C  →  "
      f"scenario {pred_sce[above].mean():.2f} °C")
print(f"  Observed LST (mean)       : {lst_obs[above].mean():.2f} °C")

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
      f"vs {d_mask.mean():+.3f} °C over the {n_above:,} changed px "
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
    f"builtup_above_{THR_TAG}pct_urbano_{MODEL_NAME}.tif",
    above.astype("float32"),
    f"1 = built-up surface > {THR_TXT}% (scenario area), 0 = not affected",
    {"threshold_pct": f"{BUILTUP_THRESHOLD:.1f}",
     "classes": "1=above, 0=not affected"},
)
write_tif(
    f"whatif_{SCEN_TAG}_delta_LST_urbano_{MODEL_NAME}.tif",
    delta,
    "Delta LST (degC) = scenario - baseline prediction",
    {"builtup_threshold_pct": f"{BUILTUP_THRESHOLD:.1f}",
     "builtup_divisor": f"{BUILTUP_DIVISOR:g}",
     "height_factor": f"{HEIGHT_FACTOR:g}",
     "height_cap_m": f"{HEIGHT_CAP_M:g}",
     "n_pixels_changed": f"{n_above}",
     "n_pixels_capped": f"{n_capped}"},
)
write_tif(
    f"whatif_{SCEN_TAG}_LST_urbano_{MODEL_NAME}.tif",
    pred_sce,
    f"Predicted LST (degC) under the morphology scenario ({SCEN_TXT})",
    {"builtup_threshold_pct": f"{BUILTUP_THRESHOLD:.1f}",
     "builtup_divisor": f"{BUILTUP_DIVISOR:g}",
     "height_factor": f"{HEIGHT_FACTOR:g}",
     "height_cap_m": f"{HEIGHT_CAP_M:g}"},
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
        arr[ur_rows, ur_cols] = above.astype("float32")
    elif kind == "delta":
        arr[ur_rows, ur_cols] = delta
    else:
        arr[ur_rows, ur_cols] = pred_sce
    return np.ma.masked_invalid(arr)


left, top = ref_transform.c, ref_transform.f
right, bottom = left + width * ref_transform.a, top + height * ref_transform.e
extent = (left, right, bottom, top)

panels = [
    ("mask", f"Built-up surface > {THR_TXT}% (scenario area)",
     ListedColormap(["#e0e0e0", "#8c2d04"]),
     Normalize(vmin=0, vmax=1), ""),
    ("delta", "ΔLST: scenario - baseline (°C)",
     cm.RdBu_r, TwoSlopeNorm(vmin=DELTA_VMIN, vcenter=0.0, vmax=DELTA_VMAX),
     f"blue = cooling / red = warming  ({DELTA_VMIN:g} to {DELTA_VMAX:+g} °C, "
     "same scale in 08b/08c)"),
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
        cbar.set_ticklabels(["not affected", "in scenario"])

png = OUT_DIR / f"whatif_{SCEN_TAG}_panels_{MODEL_NAME}.png"
fig.savefig(png, dpi=160, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print(f"  {png.name}")


# =============================================================================
#%% RESUMO
# =============================================================================

print("\n" + "="*68)
print("SUMMARY — 08d_what_if_scenarios_HEIGHT_CAP.py")
print("="*68)
print(f"  Urban pixels          : {n_pixels:,}")
print(f"  Scenario              : {SCEN_TXT}")
print(f"  Pixels above {THR_TXT}% built-up : {n_above:,} "
      f"({n_above / n_pixels * 100:.1f}%)")
print(f"  Height cap applied    : {n_capped:,} px "
      f"({n_capped / n_above * 100:.1f}% of affected)")
print(f"  Mean ΔLST (affected)  : {d_mask.mean():+.3f} °C")
print(f"  Mean ΔLST (urban SP)  : {delta_urb:+.3f} °C  "
      f"(all {n_pixels:,} urban px)")
print(f"  Mean LST baseline     : {pred_base[above].mean():.2f} °C  →  "
      f"scenario {pred_sce[above].mean():.2f} °C  (affected px)")
print(f"  Mean LST urban SP     : {lst_base_urb:.2f} °C  →  "
      f"scenario {lst_sce_urb:.2f} °C")
print(f"  Exported to           : {OUT_DIR}")
for p in sorted(OUT_DIR.glob(f"*{SCEN_TAG}*")) + [
        OUT_DIR / f"builtup_above_{THR_TAG}pct_urbano_{MODEL_NAME}.tif"]:
    print(f"    {p.name}")
print("="*68 + "\n")
