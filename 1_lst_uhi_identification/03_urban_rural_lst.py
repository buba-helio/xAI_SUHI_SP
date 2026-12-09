# -*- coding: utf-8 -*-
"""
03_urban_rural_lst.py — UHI São Paulo
========================================
Comparison of surface temperature between the urban and rural areas of the
municipality of São Paulo, from the LST raster.

Pipeline:
  1) Load the LST raster (original grid)
  2) Build the spatial masks: SP boundary, urban zones (PDE) and water (MNDWI)
  3) Compare urban x rural LST -> urban_rural_stats.csv
  4) Hotspot-threshold sensitivity analysis (SUHII_z > 1)
     -> sensitivity_*.csv and figures (distribution and hotspot maps)
  5) Export the z-score raster in 0.5 sigma bands (urban reference)
     -> lst_sigma_bands_urban.tif / .csv



Output -> outputs/1_lst_uhi_identification/
          urban_rural_stats.csv
          sensitivity_thresholds.csv
          sensitivity_distribution_stats.csv
          fig_sensitivity_urban_lst_distribution.png
          lst_sigma_bands_urban.tif
          lst_sigma_bands_urban.csv

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize as _rasterize

from config import RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR, ZONING_PATH

print("\n" + "="*65)
print("03 — URBAN x RURAL LST — UHI São Paulo")
print("="*65)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

MNDWI_THRESH = 0.2       # pixels with MNDWI > 0.2 excluded from the comparison

URBAN_FIELD = "nm_perimetro_divisao_pde"
URBAN_VALUE = "Zona Urbana"

OUT_DIR = OUTPUT_DIR / "1_lst_uhi_identification"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
#%% 2) LOAD LST RASTER — ORIGINAL GRID
# =============================================================================

print("\nCarregando raster LST ...")

with rasterio.open(RASTER_FILES["LST"]) as src:
    lst_orig       = src.read(1).astype("float32")
    orig_transform = src.transform
    orig_crs       = src.crs
    orig_height    = src.height
    orig_width     = src.width
    orig_nodata    = src.nodata

if orig_nodata is not None and np.issubdtype(lst_orig.dtype, np.floating):
    lst_orig_valid = np.isfinite(lst_orig) & ~np.isclose(lst_orig, orig_nodata)
else:
    lst_orig_valid = np.isfinite(lst_orig)

print(f"  Grid original : {orig_height} × {orig_width} px")
print(f"  CRS           : {orig_crs}")
print(f"  Pixel size    : {abs(orig_transform.a):.1f} m")


# =============================================================================
#%% 3) MASKS ON THE ORIGINAL GRID
# =============================================================================

print("\nBuilding spatial masks ...")

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != orig_crs:
    boundary = boundary.to_crs(orig_crs)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=(orig_height, orig_width),
    transform=orig_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)

zoning = gpd.read_file(ZONING_PATH)
if zoning.crs != orig_crs:
    zoning = zoning.to_crs(orig_crs)
urban_zones = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]

urban_mask = _rasterize(
    [(geom, 1) for geom in urban_zones.geometry],
    out_shape=(orig_height, orig_width),
    transform=orig_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)

rural_mask = sp_mask & ~urban_mask

with rasterio.open(RASTER_FILES["MNDWI"]) as src_m:
    mndwi = src_m.read(1).astype("float32")
water_mask = np.isfinite(mndwi) & (mndwi > MNDWI_THRESH)

valid_sp    = sp_mask & lst_orig_valid
valid_urban = sp_mask & urban_mask & lst_orig_valid & ~water_mask
valid_rural = sp_mask & rural_mask & lst_orig_valid & ~water_mask
n_water_sp  = int((sp_mask & water_mask).sum())

print(f"  Pixels SP            : {valid_sp.sum():,}")
print(f"  Pixels urbanos (ref) : {valid_urban.sum():,}  "
      f"({valid_urban.sum()/valid_sp.sum()*100:.1f}% of SP, water excluded)")
print(f"  Pixels rurais        : {valid_rural.sum():,}")
print(f"  Water pixels in SP   : {n_water_sp:,}  "
      f"({n_water_sp/sp_mask.sum()*100:.1f}%)")


# =============================================================================
#%% 4) URBAN x RURAL STATISTICS
# =============================================================================

print("\nComputing LST statistics ...")

lst_mean_urban = float(lst_orig[valid_urban].mean())
lst_std_urban  = float(lst_orig[valid_urban].std())
lst_mean_rural = float(lst_orig[valid_rural].mean())
lst_std_rural  = float(lst_orig[valid_rural].std())
lst_mean_sp    = float(lst_orig[valid_sp].mean())
delta_ur       = lst_mean_urban - lst_mean_rural

print(f"  Urban mean LST   : {lst_mean_urban:.4f} °C")
print(f"  Urban LST std    : {lst_std_urban:.4f} °C")
print(f"  Rural mean LST   : {lst_mean_rural:.4f} °C")
print(f"  Rural LST std    : {lst_std_rural:.4f} °C")
print(f"  SP mean LST      : {lst_mean_sp:.4f} °C")
print(f"  Δ urban-rural    : {delta_ur:.4f} °C")

stats_rows = [
    {
        "zone":                       "urban",
        "n_px":                       int(valid_urban.sum()),
        "lst_mean_c":                 lst_mean_urban,
        "lst_std_c":                  lst_std_urban,
        "delta_urban_minus_rural_c":  delta_ur,
        "n_px_municipality":          int(valid_sp.sum()),
        "lst_mean_municipality_c":    lst_mean_sp,
        "n_px_water_municipality":    int(n_water_sp),
        "mndwi_threshold":            MNDWI_THRESH,
    },
    {
        "zone":                       "rural",
        "n_px":                       int(valid_rural.sum()),
        "lst_mean_c":                 lst_mean_rural,
        "lst_std_c":                  lst_std_rural,
        "delta_urban_minus_rural_c":  delta_ur,
        "n_px_municipality":          int(valid_sp.sum()),
        "lst_mean_municipality_c":    lst_mean_sp,
        "n_px_water_municipality":    int(n_water_sp),
        "mndwi_threshold":            MNDWI_THRESH,
    },
]
pd.DataFrame(stats_rows).to_csv(
    OUT_DIR / "urban_rural_stats.csv", index=False, float_format="%.4f"
)
print(f"\n  Saved: urban_rural_stats.csv (2 rows: urban, rural)")


# =============================================================================
#%% 5) FINAL SUMMARY
# =============================================================================

print("\n" + "="*65)
print("SUMMARY — 03_urban_rural_lst.py")
print("="*65)
print(f"\n  Reference : Urban Zone without water (MNDWI>{MNDWI_THRESH})")
print(f"  Urban mean LST   : {lst_mean_urban:.4f} °C")
print(f"  Urban LST std    : {lst_std_urban:.4f} °C")
print(f"  Rural mean LST   : {lst_mean_rural:.4f} °C")
print(f"  LST std rural     : {lst_std_rural:.4f} °C")
print(f"  Δ urban-rural    : {delta_ur:.4f} °C")
print(f"\n  Urban pixels      : {valid_urban.sum():,}")
print(f"  Rural pixels      : {valid_rural.sum():,}")
print(f"\n  Exported to       : {OUT_DIR}")
print(f"    urban_rural_stats.csv")
print("="*65 + "\n")


# =============================================================================
#%% 6) HOTSPOT-THRESHOLD SENSITIVITY ANALYSIS
# =============================================================================
# Question: does the hotspot threshold (SUHII > 1, i.e. LST > urban mean + 1σ)
# hold even when the urban LST is not normal?
# The classification is repeated with alternative cut-offs:
#   - mean + kσ (k = 0.5, 1, 1.5, 2)
#   - percentiles of urban LST (P85, P90), which do not assume normality
# All cut-offs are applied to ALL pixels of the municipality, and the classified
# area is expressed over the municipality and over the urban area.

from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("\n" + "="*65)
print("06 — HOTSPOT-THRESHOLD SENSITIVITY")
print("="*65)

# ---- parameters -------------------------------------------------------------
SENS_SIGMA_K     = [0.5, 1.0, 1.5, 2.0]
SENS_PERCENTILES = [85, 90]
BASE_K           = 1.0                       # adopted criterion (SUHII > 1)
BASE_LABEL       = f"mean + {BASE_K:g}σ"     # must be in SENS_SIGMA_K

# ---- urban LST distribution ---------------------------------------------
v_urban = lst_orig[valid_urban].astype("float64")
v_sp    = lst_orig[valid_sp].astype("float64")
n_sp, n_urb = v_sp.size, v_urban.size

mean_u, std_u = lst_mean_urban, lst_std_urban
med_u  = float(np.median(v_urban))
skew_u = float(stats.skew(v_urban))          # normal = 0; < 0 = long cold tail
q = np.percentile(v_urban, [5, 25, 75, 95])

pd.DataFrame([{
    "n_px_urban":        int(n_urb),
    "mean_c":            round(mean_u, 4),
    "std_c":             round(std_u, 4),
    "median_c":          round(med_u, 4),
    "mean_minus_median": round(mean_u - med_u, 4),
    "skewness":          round(skew_u, 4),
    "p05_c": round(q[0], 3), "p25_c": round(q[1], 3),
    "p75_c": round(q[2], 3), "p95_c": round(q[3], 3),
}]).to_csv(OUT_DIR / "sensitivity_distribution_stats.csv",
           index=False, encoding="utf-8-sig")

print("\nDistribution of urban LST (SUHII reference):")
print(f"  mean = {mean_u:.3f} °C | median = {med_u:.3f} °C | σ = {std_u:.3f} °C")
print(f"  skewness = {skew_u:.3f} (normal = 0)")
print("  Note: with millions of pixels, formal tests (Shapiro etc.) reject "
      "normality trivially; the skewness and the comparison with the "
      "values expected under normality (below) are more informative.")

# ---- criteria --------------------------------------------------------------
criteria = []   # (type, label, threshold °C, k)
for k in SENS_SIGMA_K:
    criteria.append(("sigma", f"mean + {k:g}σ", mean_u + k * std_u, k))
for p in SENS_PERCENTILES:
    criteria.append(("percentile", f"P{p} urban LST",
                     float(np.percentile(v_urban, p)), None))

# ---- classification with each criterion ----------------------------------------
rows = []
for ctype, label, thr, k in criteria:
    n_hot_sp  = int((v_sp > thr).sum())
    n_hot_urb = int((v_urban > thr).sum())
    rows.append({
        "criterion":           label,
        "type":                ctype,
        "adopted":             label == BASE_LABEL,
        "threshold_c":         round(thr, 3),
        "pct_municipality":    round(n_hot_sp / n_sp * 100, 2),
        "pct_urban_area":      round(n_hot_urb / n_urb * 100, 2),
        "normal_expected_pct": (round((1 - stats.norm.cdf(k)) * 100, 2)
                                if ctype == "sigma" else np.nan),
        "n_px_hotspot":        n_hot_sp,
    })

sens_df = pd.DataFrame(rows)
sens_df.to_csv(OUT_DIR / "sensitivity_thresholds.csv",
               index=False, encoding="utf-8-sig")

# ---- terminal output --------------------------------------------------
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("\nResults per criterion (threshold applied to the whole municipality):")
print(sens_df[["criterion", "threshold_c", "pct_municipality", "pct_urban_area",
               "normal_expected_pct"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("  (normal_expected_pct = % expected if urban LST were normal; "
      "compare with pct_urban_area)")

b = sens_df[sens_df["adopted"]].iloc[0]
thr_base = float(b["threshold_c"])
pct_rank = float((v_urban <= thr_base).mean() * 100)

print(f"\nAdopted criterion ({BASE_LABEL}): threshold = {thr_base:.2f} °C")
print(f"  % of municipality  : {b['pct_municipality']:.2f}   (manuscript: 9.17)")
print(f"  % of urban area    : {b['pct_urban_area']:.2f}   (manuscript: 13.12)")
print("  >> If it does not match the manuscript, check the raster/LST version and "
      "the denominators (with/without water pixels in the municipality).")
print(f"  Expected under normality at +{BASE_K:g}σ: "
      f"{(1 - stats.norm.cdf(BASE_K)) * 100:.2f}% of pixels")
print(f"  The adopted threshold equals percentile {pct_rank:.1f} of urban LST")

p85 = sens_df[sens_df["criterion"] == "P85 urban LST"].iloc[0]
print(f"  P85 threshold = {p85['threshold_c']:.2f} °C "
      f"(difference from the adopted one: {thr_base - float(p85['threshold_c']):.2f} °C)")

pm = sens_df["pct_municipality"]
print(f"\nHotspot-area variation (municipality): {pm.min():.2f}% to {pm.max():.2f}% "
      f"across the {len(sens_df)} criteria")

# ---- Colours and percentile thresholds -----------------------------------------
PCT_COLORS = {85: "#e67e22", 90: "#b8860b"}
pct_thr = {p: float(sens_df.loc[sens_df["criterion"] == f"P{p} urban LST",
                                 "threshold_c"].iloc[0])
           for p in SENS_PERCENTILES}


def draw_urban_lst_distribution(ax, title=None):
    lo, hi = np.percentile(v_urban, [0.1, 99.9])
    ax.hist(v_urban, bins=100, range=(lo, hi), density=True,
            color="#9ecae1", edgecolor="none", label="Urban LST (observed)")
    xs = np.linspace(lo, hi, 400)
    ax.plot(xs, stats.norm.pdf(xs, mean_u, std_u), "k--", lw=1.2,
            label="Normal (same mean, σ)")
    ax.axvline(mean_u, color="#2166ac", lw=1.4,
               label=f"Mean: {mean_u:.2f} °C")
    ax.axvline(med_u, color="#1b7837", lw=1.6, ls="-.",
               label=f"Median: {med_u:.2f} °C")
    ax.axvline(thr_base, color="#c0392b", lw=1.6,
               label=f"Adopted (mean + {BASE_K:g}σ): {thr_base:.2f} °C")
    for p in SENS_PERCENTILES:
        ax.axvline(pct_thr[p], color=PCT_COLORS[p], lw=1.4, ls=":",
                   label=f"P{p}: {pct_thr[p]:.2f} °C")
    ax.set_xlabel("LST (°C)")
    ax.set_ylabel("Density")
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)


# ---- Figure: distribution only ------------------------------------------
fig, ax = plt.subplots(figsize=(7.4, 4.6))
draw_urban_lst_distribution(
    ax,
    title="Urban LST distribution and the adopted hotspot threshold "
          f"(skewness = {skew_u:.2f})")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_sensitivity_urban_lst_distribution.png", dpi=300)
plt.close(fig)


# ---- summary -----------------------------------------------------------------
print(f"\n  Exported to       : {OUT_DIR}")
print("    sensitivity_thresholds.csv")
print("    sensitivity_distribution_stats.csv")
print("    fig_sensitivity_urban_lst_distribution.png")
print("="*65 + "\n")


# =============================================================================
#%% 7) Z-SCORE RASTER IN σ BANDS (0.5σ) — URBAN REFERENCE
# =============================================================================
# Each pixel of the municipality receives the class of its z-score = (LST - urban
# mean) / urban σ, in 0.5σ bands between -2σ and +2σ, with open tails beyond
# those limits. The reference is the same as for SUHII, so the lower bound of the
# "mean + 1σ" class is exactly the hotspot threshold of section 6.

print("\n" + "="*65)
print("07 — Z-SCORE RASTER IN σ BANDS (0.5σ) — URBAN REFERENCE")
print("="*65)

SIGMA_EDGES = np.arange(-2.0, 2.01, 0.5)   # -2, -1.5, -1, -0.5, 0, +0.5, +1, +1.5, +2 σ
BANDS_EXCLUDE_WATER = False                # True -> water (MNDWI) becomes nodata in the raster
BAND_COLORS = ["#313695", "#4575b4", "#74add1", "#abd9e9", "#e0f3f8",
               "#fee090", "#fdae61", "#f46d43", "#d73027", "#a50026"]


def k_label(k):
    if k == 0:
        return "mean"
    return f"mean {'+' if k > 0 else '-'} {abs(k):g}σ"


band_labels = []
for i in range(len(SIGMA_EDGES) + 1):
    if i == 0:
        band_labels.append(f"< {k_label(SIGMA_EDGES[0])}")
    elif i == len(SIGMA_EDGES):
        band_labels.append(f"> {k_label(SIGMA_EDGES[-1])}")
    else:
        band_labels.append(f"{k_label(SIGMA_EDGES[i - 1])} a {k_label(SIGMA_EDGES[i])}")

band_valid = valid_sp.copy()
if BANDS_EXCLUDE_WATER:
    band_valid &= ~water_mask

z_score = np.full(lst_orig.shape, np.nan, dtype="float32")
z_score[band_valid] = (lst_orig[band_valid] - mean_u) / std_u

band_cls = np.zeros(lst_orig.shape, dtype="uint8")
band_cls[band_valid] = np.digitize(z_score[band_valid], SIGMA_EDGES) + 1

tif_path = OUT_DIR / "lst_sigma_bands_urban.tif"
profile = {
    "driver": "GTiff", "height": orig_height, "width": orig_width,
    "count": 1, "dtype": "uint8", "crs": orig_crs,
    "transform": orig_transform, "nodata": 0, "compress": "deflate",
}
with rasterio.open(tif_path, "w", **profile) as dst:
    dst.write(band_cls, 1)
    dst.write_colormap(1, {
        i + 1: tuple(int(h[j:j + 2], 16) for j in (1, 3, 5)) + (255,)
        for i, h in enumerate(BAND_COLORS)
    })
    dst.set_band_description(1, "LST sigma-band (urban reference, 0.5 sigma)")
    dst.update_tags(
        REFERENCE="urban zone, water included" if not BANDS_EXCLUDE_WATER
                  else "urban zone, water excluded",
        MEAN_C=f"{mean_u:.4f}",
        STD_C=f"{std_u:.4f}",
        BAND_STEP_SIGMA="0.5",
        CLASSES="; ".join(f"{i}={lbl}" for i, lbl in enumerate(band_labels, start=1)),
        NODATA="0 = outside municipality / invalid LST",
    )

rows_bands = []
n_band = int(band_valid.sum())
for i, lbl in enumerate(band_labels, start=1):
    lo = SIGMA_EDGES[i - 2] if i > 1 else np.nan
    hi = SIGMA_EDGES[i - 1] if i <= len(SIGMA_EDGES) else np.nan
    n_px_cls = int((band_cls == i).sum())
    rows_bands.append({
        "class_id":  i,
        "label":     lbl,
        "z_min":     lo,
        "z_max":     hi,
        "lst_min_c": round(mean_u + lo * std_u, 3) if np.isfinite(lo) else np.nan,
        "lst_max_c": round(mean_u + hi * std_u, 3) if np.isfinite(hi) else np.nan,
        "color_hex": BAND_COLORS[i - 1],
        "n_px":      n_px_cls,
        "pct":       round(n_px_cls / n_band * 100, 3) if n_band else np.nan,
    })

bands_df = pd.DataFrame(rows_bands)
bands_df.to_csv(OUT_DIR / "lst_sigma_bands_urban.csv",
                index=False, encoding="utf-8-sig")

print(f"  Reference : urban mean = {mean_u:.3f} °C | urban σ = {std_u:.3f} °C")
print(f"  Classified pixels    : {n_band:,}"
      + ("  (water excluded)" if BANDS_EXCLUDE_WATER else "  (water included)"))
print()
print(bands_df[["class_id", "label", "lst_min_c", "lst_max_c", "n_px", "pct"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"\n  Sum of classes   : {int(bands_df['n_px'].sum()):,} "
      f"(expected {n_band:,})")
print(f"  mean + 1σ boundary = {mean_u + std_u:.2f} °C "
      f"(adopted hotspot threshold: {thr_base:.2f} °C)")
print(f"\n  Exported to       : {OUT_DIR}")
print("    lst_sigma_bands_urban.tif  (classes 1-10, nodata = 0, embedded palette)")
print("    lst_sigma_bands_urban.csv  (limits in σ and °C, count per class)")
print("="*65 + "\n")