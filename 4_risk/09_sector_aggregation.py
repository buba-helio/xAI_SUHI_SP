# -*- coding: utf-8 -*-
"""
09 — LST + SHAP aggregated to census sectors (zonal statistics)
================================================================
Loads the census-sector layer (SP_sectors_vulnerability.parquet) as a
GeoDataFrame and aggregates, for every sector, the per-pixel LST and the
per-pixel SHAP values produced by 07_shap_field.py.

Aggregation is done on pixel centres: the 30 m grid is rasterised with the
sector id, so each urban pixel inherits the sector that contains its centre.


Aggregates per sector
  n_px, area_m2, px_exp, cov_frac     coverage diagnostics
  lst_mean, lst_med, lst_sd, lst_p90  thermal exposure
                                      (lst_sd is NaN for single-pixel
                                      sectors: std with ddof=1)
  shap_mean_<feature>                 mean local contribution (°C, signed)
  share_<feature>                     share of pixels where the feature is the
                                      strongest heating driver (argmax SHAP)
  dom_drv, dom_drv_share              modal heating driver of the sector
  dom_act, dom_act_share              same, restricted to actionable features
                                      (topography removed)
  shap_mean_<group>                   same as shap_mean_*, after summing the
                                      members of each FEATURE_GROUPS domain
                                      (Morphology / Surface / Green cover /
                                      Topography), sign preserved
  share_<group>, dom_grp,             dominant physical domain of the sector:
  dom_grp_share                       argmax over the group sums per pixel,
                                      then the modal group of the sector

Inputs
  data/SP_sectors_vulnerability.parquet
  outputs/3_shap_analysis/shap_full_urban_AllPredictors.npz
  data/00_SaoPaulo_Mean_ST_2022-2026.tif   (grid + CRS reference)

Output → outputs/4_risk/
  sectors_LST_SHAP_AllPredictors.parquet        (GeoDataFrame, EPSG:32723)
  sectors_LST_SHAP_AllPredictors.csv            (attributes only)

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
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
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely import contains_xy

from config import (
    MODEL_NAME,
    RASTER_FILES, SECTORS_PATH, OUTPUT_DIR, TARGET,
    ACTIONABLE_PREDICTORS, FEATURE_GROUPS, SEED,
)

# Windows consoles often default to a legacy code page that cannot encode the
# °C / glyphs printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 65)
print("09 — LST + SHAP ZONAL AGGREGATION (CENSUS SECTORS)")
print("=" * 65)

np.random.seed(SEED)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

N_CHECK    = 100 # sectors used in the pixel-assignment validation

SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"
RISK_DIR = OUTPUT_DIR / "4_risk"
RISK_DIR.mkdir(parents=True, exist_ok=True)

NPZ_PATH = SHAP_DIR / f"shap_full_urban_{MODEL_NAME}.npz"

for p in (SECTORS_PATH, NPZ_PATH, RASTER_FILES[TARGET]):
    if not Path(p).exists():
        raise FileNotFoundError(f"\n  File not found: {p}")

print(f"\n  Model       : {MODEL_NAME}")
print(f"  Sectors     : {SECTORS_PATH.name}")
print(f"  SHAP        : {NPZ_PATH.name}")
print(f"  Output      : {RISK_DIR}")


# =============================================================================
#%% 2) LOAD SECTORS AND REFERENCE GRID
# =============================================================================

print("\nLoading census sectors ...")
t0 = time.time()

sectors = gpd.read_parquet(SECTORS_PATH)
print(f"  Sectors     : {len(sectors):,}")
print(f"  Origin CRS  : {sectors.crs.to_string()}")

with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_crs       = src.crs
    ref_transform = src.transform
    height, width = src.height, src.width

px_area = abs(ref_transform.a * ref_transform.e)

sectors_m = sectors.to_crs(ref_crs)
area_m2   = sectors_m.area.to_numpy()
print(f"  Reproj. → {ref_crs}  ({time.time()-t0:.1f}s)")
print(f"  Pixel       : {abs(ref_transform.a):.0f} m  ({px_area:,.0f} m²)")
print(f"  Total area  : {area_m2.sum()/1e6:,.1f} km²")


# =============================================================================
#%% 3) LOAD LST + SHAP PER PIXEL
# =============================================================================

print(f"\nLoading {NPZ_PATH.name} ...")

data = np.load(NPZ_PATH)
shap_vals     = data["shap_vals"].astype("float32")
rows          = data["rows"].astype("int32")
cols          = data["cols"].astype("int32")
lst_px        = data["lst"].astype("float32")
feature_names = [str(f) for f in data["feature_names"]]
base_value    = float(data["base_value"])
del data
gc.collect()

# 07_shap_field.py marks water/nodata pixels with NaN SHAP rows
ok = np.isfinite(shap_vals).all(axis=1) & np.isfinite(lst_px)
n_drop = int((~ok).sum())
if n_drop:
    print(f"  Dropping {n_drop:,} pixels with NaN SHAP/LST (water/nodata)")
    shap_vals = shap_vals[ok]
    rows      = rows[ok]
    cols      = cols[ok]
    lst_px    = lst_px[ok]
    gc.collect()

n_pixels  = len(rows)
n_feat    = len(feature_names)
act_idx   = [i for i, f in enumerate(feature_names) if f in ACTIONABLE_PREDICTORS]
act_names = [feature_names[i] for i in act_idx]

print(f"  Pixels      : {n_pixels:,}")
print(f"  Features    : {n_feat}  →  {feature_names}")
print(f"  Actionable  : {len(act_idx)}  →  {act_names}")
print(f"  Base value  : {base_value:.2f} °C")


# =============================================================================
#%% 4) PIXEL → SECTOR (sector id rasterised onto the 30 m grid)
# =============================================================================

print("\nRasterising sector ids onto the 30 m grid ...")
t0 = time.time()

sector_labels = rasterize(
    ((geom, i + 1) for i, geom in enumerate(sectors_m.geometry)),
    out_shape=(height, width), transform=ref_transform,
    fill=0, dtype="int32", all_touched=False,
)

sid = sector_labels[rows, cols].astype("int64")   # 0 = outside every sector
del sector_labels
gc.collect()

n_sec = len(sectors_m)
cnt   = np.bincount(sid, minlength=n_sec + 1)     # cnt[0] = pixels without a sector
has   = cnt[1:] > 0
denom = np.maximum(cnt[1:], 1)

print(f"  Sectors     : {n_sec:,}  ({time.time()-t0:.1f}s)")
print(f"  Pixels w/ sector : {cnt[1:].sum():,} / {n_pixels:,} "
      f"({cnt[1:].sum()/n_pixels*100:.2f}%)")
print(f"  Pixels w/o sector: {cnt[0]:,}")
print(f"  Sectors hit      : {int(has.sum()):,}  "
      f"({int((~has).sum()):,} without urban pixels)")


# %% 4b) VALIDATION — rasterised vs explicit point-in-polygon
print(f"\nValidating pixel→sector assignment on {N_CHECK} random sectors ...")

px_x = ref_transform.c + (cols + 0.5) * ref_transform.a
px_y = ref_transform.f + (rows + 0.5) * ref_transform.e

rng      = np.random.default_rng(SEED)
sample   = rng.choice(np.flatnonzero(has), min(N_CHECK, int(has.sum())), replace=False)
mismatch = 0
total    = 0
for i in sample:
    geom = sectors_m.geometry.values[i]
    minx, miny, maxx, maxy = geom.bounds
    in_bbox = (px_x >= minx) & (px_x <= maxx) & (px_y >= miny) & (px_y <= maxy)
    n_vec   = int(contains_xy(geom, px_x[in_bbox], px_y[in_bbox]).sum())
    mismatch += abs(n_vec - int(cnt[i + 1]))
    total    += n_vec

print(f"  Mismatched pixels: {mismatch:,} / {total:,} "
      f"({mismatch/max(total, 1)*100:.3f}%)")


# =============================================================================
#%% 5) LST AGGREGATION (mean, median, sd, p90)
# =============================================================================

print("\nAggregating LST ...")
t0 = time.time()

inside = sid > 0
sid_in = sid[inside]

lst_df  = pd.DataFrame({"sid": sid_in, "lst": lst_px[inside]})
grp     = lst_df.groupby("sid")["lst"]
lst_agg = pd.DataFrame({
    "lst_mean": grp.mean(),
    "lst_med":  grp.median(),
    "lst_sd":   grp.std(),
    "lst_p90":  grp.quantile(0.90),
})
del lst_df, grp
gc.collect()


def _by_sector(series: pd.Series, fill=np.nan) -> np.ndarray:
    """Spread a sector-indexed Series (index = 1..n_sec) into a dense array."""
    out = np.full(n_sec, fill, dtype="float64")
    out[series.index.to_numpy(dtype="int64") - 1] = series.to_numpy(dtype="float64")
    return out


res = pd.DataFrame(index=pd.RangeIndex(1, n_sec + 1))
res["n_px"]     = cnt[1:]
res["area_m2"]  = area_m2
res["px_exp"]   = area_m2 / px_area
res["cov_frac"] = np.where(area_m2 > 0, cnt[1:] * px_area / area_m2, np.nan)
for c in lst_agg.columns:
    res[c] = _by_sector(lst_agg[c])

print(f"  Done ({time.time()-t0:.1f}s)  |  "
      f"Urban mean LST = {float(np.mean(lst_px)):.2f} °C")


# =============================================================================
#%% 6) SHAP AGGREGATION (mean signed + dominant driver)
# =============================================================================

print("\nAggregating SHAP ...")
t0 = time.time()

shap_in = shap_vals[inside]
del shap_vals
gc.collect()

for fi, fname in enumerate(feature_names):
    tot = np.bincount(sid_in, weights=shap_in[:, fi].astype("float64"),
                      minlength=n_sec + 1)[1:]
    mean_f = tot / denom
    mean_f[~has] = np.nan
    res[f"shap_mean_{fname}"] = mean_f
print(f"  Mean signed SHAP: {n_feat} features ({time.time()-t0:.1f}s)")

# Dominant driver = feature with the largest positive SHAP at the pixel (argmax)
print("\nDominant heating driver ...")

argmax_all = np.argmax(shap_in, axis=1).astype("int64")
comb_all   = np.bincount(sid_in * n_feat + argmax_all,
                         minlength=(n_sec + 1) * n_feat).reshape(n_sec + 1, n_feat)
share_all  = comb_all[1:] / denom[:, None]
share_all[~has] = np.nan

argmax_act = np.argmax(shap_in[:, act_idx], axis=1).astype("int64")
comb_act   = np.bincount(sid_in * len(act_idx) + argmax_act,
                         minlength=(n_sec + 1) * len(act_idx)
                         ).reshape(n_sec + 1, len(act_idx))
share_act  = comb_act[1:] / denom[:, None]
share_act[~has] = np.nan

# ── SHAP grouped into physical domains (FEATURE_GROUPS) ──────────────────────
# A domain's contribution is the RAW SIGNED sum of its members' SHAP (still °C,
# additive), so the four groups add up to the pixel's total deviation from the
# base value. The dominant domain is the argmax of those signed sums: a domain
# that nets out to a cooling effect can never win, which is what "what heats
# this pixel" means.
print("\nGrouped SHAP (physical domains) ...")

grp_names = list(FEATURE_GROUPS)
grp_idx   = {g: [feature_names.index(f) for f in members if f in feature_names]
             for g, members in FEATURE_GROUPS.items()}

missing = [f for members in FEATURE_GROUPS.values() for f in members
           if f not in feature_names]
if missing:
    raise RuntimeError(f"FEATURE_GROUPS names not in the model: {missing}")

grp_px = np.column_stack(
    [shap_in[:, idx].sum(axis=1) for idx in grp_idx.values()]
).astype("float32")
n_grp     = len(grp_names)
rows_has  = np.arange(n_sec)[has]

for gi, gname in enumerate(grp_names):
    tot = np.bincount(sid_in, weights=grp_px[:, gi].astype("float64"),
                      minlength=n_sec + 1)[1:]
    mean_g = tot / denom
    mean_g[~has] = np.nan
    res[f"shap_mean_{gname.replace(' ', '')}"] = mean_g

argmax_grp = np.argmax(grp_px, axis=1).astype("int64")
comb_grp   = np.bincount(sid_in * n_grp + argmax_grp,
                         minlength=(n_sec + 1) * n_grp).reshape(n_sec + 1, n_grp)
share_grp  = comb_grp[1:] / denom[:, None]
share_grp[~has] = np.nan

for gi, gname in enumerate(grp_names):
    res[f"share_{gname.replace(' ', '')}"] = share_grp[:, gi]

dom_gi = np.full(n_sec, -1, dtype="int64")
dom_gi[has] = np.argmax(share_grp[has], axis=1)

res["dom_grp"]       = ""
res["dom_grp_share"] = np.nan
res.loc[has, "dom_grp"]       = [grp_names[i] for i in dom_gi[has]]
res.loc[has, "dom_grp_share"] = share_grp[rows_has, dom_gi[has]]

for gi, gname in enumerate(grp_names):
    col   = "shap_mean_" + gname.replace(" ", "")
    share = float(np.nanmean(share_grp[:, gi])) * 100
    print(f"    {gname:<14s} mean {res[col].mean():6.3f} °C  "
          f"| dominant in {share:6.2f}% of pixels")

del grp_px, argmax_grp
gc.collect()

del shap_in, argmax_all, argmax_act
gc.collect()

for fi, fname in enumerate(feature_names):
    res[f"share_{fname}"] = share_all[:, fi]

dom_i  = np.full(n_sec, -1, dtype="int64")
dom_ai = np.full(n_sec, -1, dtype="int64")
dom_i[has]  = np.argmax(share_all[has], axis=1)
dom_ai[has] = np.argmax(share_act[has], axis=1)

res["dom_drv"]       = ""
res["dom_drv_share"] = np.nan
res["dom_act"]       = ""
res["dom_act_share"] = np.nan

rows_has = np.arange(n_sec)[has]
res.loc[has, "dom_drv"]       = [feature_names[i] for i in dom_i[has]]
res.loc[has, "dom_drv_share"] = share_all[rows_has, dom_i[has]]
res.loc[has, "dom_act"]       = [act_names[i] for i in dom_ai[has]]
res.loc[has, "dom_act_share"] = share_act[rows_has, dom_ai[has]]

print("\n  City-wide share of pixels by dominant driver (all features):")
for fi in np.argsort(share_all[has].mean(axis=0))[::-1]:
    print(f"    {feature_names[fi]:<16s} {share_all[has][:, fi].mean()*100:6.2f}%")
print("\n  ... restricted to actionable features:")
for ai in np.argsort(share_act[has].mean(axis=0))[::-1]:
    print(f"    {act_names[ai]:<16s} {share_act[has][:, ai].mean()*100:6.2f}%")


# =============================================================================
#%% 7) BUILD THE GEODATAFRAME, SAVE
# =============================================================================

print("\nBuilding output GeoDataFrame ...")

attrs = sectors.drop(columns="geometry").reset_index(drop=True)
out = gpd.GeoDataFrame(
    pd.concat([attrs, res.reset_index(drop=True)], axis=1),
    geometry=sectors_m.geometry.reset_index(drop=True),
    crs=ref_crs,
)

pq_path  = RISK_DIR / f"sectors_LST_SHAP_{MODEL_NAME}.parquet"
csv_path = RISK_DIR / f"sectors_LST_SHAP_{MODEL_NAME}.csv"

out.to_parquet(pq_path, index=False)
out.drop(columns="geometry").to_csv(csv_path, index=False, encoding="utf-8-sig")

print(f"  {pq_path.name}  ({pq_path.stat().st_size/1024**2:.1f} MB)")
print(f"  {csv_path.name}  ({csv_path.stat().st_size/1024**2:.1f} MB)")


# =============================================================================
#%% SUMMARY
# =============================================================================

cov = out.loc[has, "cov_frac"]

print("\n" + "=" * 65)
print("SUMMARY — 09 (LST + SHAP by census sector)")
print("=" * 65)
print(f"  Total sectors         : {n_sec:,}")
print(f"  Sectors with pixels   : {int(has.sum()):,}  "
      f"({int(has.sum())/n_sec*100:.1f}%)")
print(f"  Sectors without pixels: {int((~has).sum()):,}  (NaN in the aggregates)")
print(f"  Pixels assigned       : {cnt[1:].sum():,} of {n_pixels:,}")
print(f"  Coverage (cov_frac)   : median {cov.median():.3f} | "
      f"p05 {cov.quantile(0.05):.3f} | p95 {cov.quantile(0.95):.3f}")
print(f"  Mean LST (sectors)    : {out['lst_mean'].mean():.2f} °C  "
      f"[{out['lst_mean'].min():.1f} – {out['lst_mean'].max():.1f}]")

top = out.nlargest(5, "lst_mean")[
    ["CD_SETOR", "n_px", "lst_mean", "dom_act", "dom_act_share", "prop_vuln"]
]
print("\n  5 hottest sectors (mean LST):")
print(top.to_string(index=False))

print(f"\n  Exported columns     : {len(out.columns)}")
print(f"  Layer CRS            : {out.crs.to_string()}")
print(f"  Exported to          : {RISK_DIR}")
print("=" * 65 + "\n")
