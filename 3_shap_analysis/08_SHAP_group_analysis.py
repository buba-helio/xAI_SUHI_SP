# -*- coding: utf-8 -*-
"""
08_SHAP_group_analysis.py — SHAP aggregated by physical group (urban SP)
=========================================================================
Collapses the 8 per-feature SHAP columns written by 07_shap_field.py into the
four physical domains of config.FEATURE_GROUPS and classifies every urban
pixel by its dominant group, twice:

  SIGNED     argmax of the summed signed SHAP of each group — which group
             pushes the pixel's LST up the most (SHAP is additive, so the
             group sums still add up to pred − base).
  ABSOLUTE   argmax of the summed |SHAP| of each group — which group moves
             the pixel's LST the most, regardless of direction.

Input  → outputs/3_shap_analysis/shap_full_urban_AllPredictors.npz  (script 07)

Output → outputs/3_shap_analysis/
  shap_group_signed_urbano_AllPredictors_float32.tif
  shap_group_signed_urbano_AllPredictors_uint8_palette.tif
  shap_group_abs_urbano_AllPredictors_float32.tif
  shap_group_abs_urbano_AllPredictors_uint8_palette.tif

Class id = 1..4 in the order of FEATURE_GROUPS; nodata = -9999 (float32) or
0 (uint8, palette embedded). Statistics are printed by LST stratum: below /
above the urban mean, below / above the 41.9 °C hotspot threshold, and all
pixels.

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import gc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio

from config import FEATURE_GROUPS, OUTPUT_DIR, RASTER_FILES, TARGET, MODEL_NAME

# Windows consoles may use a legacy code page that cannot encode the accents
# printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

HOTSPOT_C  = 41.9        # mean + 1σ of the urban LST (THRESHOLD_C in 12_prioritization)
NODATA_F32 = -9999.0

SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"
NPZ_PATH = SHAP_DIR / f"shap_full_urban_{MODEL_NAME}.npz"

# One colour per group, only used by the uint8 palette TIF
GROUP_COLORS = {
    "Morphology":  "#d95f02",
    "Surface":     "#e6ab02",
    "Green cover": "#1b9e77",
    "Topography":  "#7570b3",
}

print("\n" + "="*66)
print(f"08 — SHAP GROUP ANALYSIS — URBAN SÃO PAULO ({MODEL_NAME})")
print("="*66)

if not NPZ_PATH.exists():
    raise FileNotFoundError(
        f"\n  {NPZ_PATH} not found.\n"
        "  Run 07_shap_field.py first."
    )


# =============================================================================
#%% 2) LOAD SHAP FIELD
# =============================================================================

print(f"\nLoading {NPZ_PATH.name} ...")
with np.load(NPZ_PATH) as data:
    shap_vals  = data["shap_vals"].astype("float32")
    rows       = data["rows"].astype("int32")
    cols       = data["cols"].astype("int32")
    lst_vals   = data["lst"].astype("float32")
    feat_names = [str(f) for f in data["feature_names"]]
    base_value = float(data["base_value"])

# 07_shap_field.py marks water/nodata pixels with NaN SHAP rows — drop first
ok = np.isfinite(shap_vals).all(axis=1) & np.isfinite(lst_vals)
n_drop = int((~ok).sum())
if n_drop:
    print(f"  Dropping {n_drop:,} pixels with NaN SHAP/LST (water/nodata)")
    shap_vals = shap_vals[ok]
    rows      = rows[ok]
    cols      = cols[ok]
    lst_vals  = lst_vals[ok]

n_pixels = len(rows)
print(f"  Pixels: {n_pixels:,} | Features: {len(feat_names)} | "
      f"base value: {base_value:.2f} °C")


# =============================================================================
#%% 3) AGGREGATION BY PHYSICAL GROUP
# =============================================================================

groups = list(FEATURE_GROUPS)
missing = [f for feats in FEATURE_GROUPS.values() for f in feats
           if f not in feat_names]
if missing:
    raise KeyError(f"Features in FEATURE_GROUPS absent from the npz: {missing}")

col_idx = {g: [feat_names.index(f) for f in feats]
           for g, feats in FEATURE_GROUPS.items()}

sum_signed = np.column_stack([shap_vals[:, ix].sum(axis=1)
                              for ix in col_idx.values()])
sum_abs = np.column_stack([np.abs(shap_vals[:, ix]).sum(axis=1)
                           for ix in col_idx.values()])

print("\n  Groups (class id → members):")
for gi, g in enumerate(groups, start=1):
    print(f"    {gi} = {g:<12s} ← {', '.join(FEATURE_GROUPS[g])}")


# =============================================================================
#%% 4) CLASSIFICATION: DOMINANT GROUP
# =============================================================================

cls_signed = np.argmax(sum_signed, axis=1) + 1
cls_abs    = np.argmax(sum_abs, axis=1) + 1

max_signed = sum_signed.max(axis=1)
n_no_pos = int((max_signed <= 0).sum())
n_ties_signed = int(((sum_signed == max_signed[:, None]).sum(axis=1) > 1).sum())
n_ties_abs = int(((sum_abs == sum_abs.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum())
agree = float((cls_signed == cls_abs).mean())


def counts(cls, mask):
    return np.bincount(cls[mask], minlength=len(groups) + 1)[1:]


def row_counts(cls, mask, n):
    c = counts(cls, mask)
    return " | ".join(f"{g:<12s}{v:>9,} ({v / n * 100:4.1f}%)"
                      for g, v in zip(groups, c))


# =============================================================================
#%% 5) TERMINAL STATISTICS
# =============================================================================

print("\n" + "-"*66)
print("MEAN CONTRIBUTION BY GROUP (all valid pixels)")
print("-"*66)
tot_abs_mean = float(sum_abs.sum(axis=1).mean())
print(f"  {'group':<13s}{'mean SHAP':>13s}{'mean |SHAP|':>15s}{'share |SHAP|':>15s}")
for gi, g in enumerate(groups):
    print(f"  {g:<13s}{sum_signed[:, gi].mean():>+13.3f}"
          f"{sum_abs[:, gi].mean():>15.3f}"
          f"{sum_abs[:, gi].mean() / tot_abs_mean * 100:>14.1f}%")

mean_lst = float(lst_vals.mean())
strata = [
    (f"LST <  mean ({mean_lst:5.2f} °C)", lst_vals <  mean_lst),
    (f"LST >= mean ({mean_lst:5.2f} °C)", lst_vals >= mean_lst),
    (f"LST <  {HOTSPOT_C:4.1f} °C hotspot", lst_vals <  HOTSPOT_C),
    (f"LST >= {HOTSPOT_C:4.1f} °C hotspot", lst_vals >= HOTSPOT_C),
    ("All pixels", np.ones(n_pixels, dtype=bool)),
]

print("\n" + "-"*66)
print("DOMINANT GROUP BY LST STRATUM")
print("-"*66)
for title, mask in strata:
    n = int(mask.sum())
    print(f"\n  {title:<28s} n = {n:>9,} ({n / n_pixels * 100:5.1f}%)")
    if n == 0:
        print("    (no pixels)")
        continue
    print(f"    SIGNED   {row_counts(cls_signed, mask, n)}")
    print(f"    ABSOLUTE {row_counts(cls_abs, mask, n)}")

print("\n" + "-"*66)
print("MEAN LST BY DOMINANT GROUP (all pixels)")
print("-"*66)
for name, cls in (("SIGNED", cls_signed), ("ABSOLUTE", cls_abs)):
    parts = []
    for gi, g in enumerate(groups, start=1):
        m = cls == gi
        parts.append(f"{g}: {lst_vals[m].mean():5.2f} °C" if m.any()
                     else f"{g}:   -  ")
    print(f"  {name:<9s} " + " | ".join(parts))

print(f"\n  SIGNED x ABSOLUTE agreement    : {agree * 100:.1f}% of pixels")
print(f"  No positive group (net cooling): {n_no_pos:,} px "
      f"({n_no_pos / n_pixels * 100:.2f}%) — the signed argmax returns the "
      "group that cools the least")
print(f"  Ties at the maximum           : signed {n_ties_signed:,} | "
      f"abs {n_ties_abs:,}")


# =============================================================================
#%% 6) EXPORTAR OS TIFs
# =============================================================================

print("\n" + "-"*66)
print("EXPORTANDO TIFs")
print("-"*66)

with rasterio.open(RASTER_FILES[TARGET]) as src:
    height, width = src.height, src.width
    base_prof = dict(driver="GTiff", height=height, width=width, count=1,
                     crs=src.crs, transform=src.transform, compress="deflate")

classes_tag = "; ".join(f"{i}={g}" for i, g in enumerate(groups, start=1))
band_desc = f"Dominant SHAP group — 1..{len(groups)}"


def write_group_tifs(cls, kind):
    """Same classification as float32 (-9999) and as uint8 + palette (0)."""
    path = SHAP_DIR / f"shap_group_{kind}_urbano_{MODEL_NAME}_float32.tif"
    arr = np.full((height, width), NODATA_F32, dtype="float32")
    arr[rows, cols] = cls
    with rasterio.open(path, "w", **base_prof, dtype="float32",
                       nodata=NODATA_F32, predictor=3) as dst:
        dst.write(arr, 1)
        dst.set_band_description(1, band_desc)
        dst.update_tags(classification=kind, classes=classes_tag,
                        base_value=f"{base_value:.6f}")
    print(f"  {path.name}")
    del arr

    path = SHAP_DIR / f"shap_group_{kind}_urbano_{MODEL_NAME}_uint8_palette.tif"
    arr8 = np.zeros((height, width), dtype="uint8")
    arr8[rows, cols] = cls.astype("uint8")
    with rasterio.open(path, "w", **base_prof, dtype="uint8",
                       nodata=0, predictor=2) as dst:
        dst.write(arr8, 1)
        dst.write_colormap(1, {
            i: tuple(int(GROUP_COLORS[g][j:j + 2], 16) for j in (1, 3, 5)) + (255,)
            for i, g in enumerate(groups, start=1)})
        dst.set_band_description(1, band_desc)
        dst.update_tags(classification=kind, classes=classes_tag,
                        base_value=f"{base_value:.6f}")
    print(f"  {path.name}  (paleta embutida)")
    del arr8
    gc.collect()


write_group_tifs(cls_signed, "signed")
write_group_tifs(cls_abs, "abs")


# =============================================================================
#%% RESUMO
# =============================================================================

print("\n" + "="*66)
print("SUMMARY — 08_SHAP_group_analysis.py")
print("="*66)
print(f"  Urban pixels     : {n_pixels:,}  (dropped {n_drop:,})")
print(f"  Groups           : {', '.join(f'{i}={g}' for i, g in enumerate(groups, 1))}")
print(f"  Mean LST         : {mean_lst:.2f} °C | hotspot threshold: {HOTSPOT_C:.1f} °C")
print(f"  Exportado em     : {SHAP_DIR}")
print("="*66 + "\n")
