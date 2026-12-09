# -*- coding: utf-8 -*-
"""
13 — Dominant modifiable heating driver per census sector
COMPARISON BETWEEN URBAN COOL ISLAND AND SURFACE URBAN HEAT ISLANDS
=========================================================
Sector-level reading of the AllPredictors SHAP field. Each census sector is
described by the mean signed SHAP of its *modifiable* predictors, and the
predictor with the largest mean contribution is its dominant heating driver.
The result is cross-tabulated against the priority classes of script 12.

Two scopes, written side by side so the urban result stays comparable with the
earlier runs:

  urban      urban SHAP field, shap_full_urban (PDE 2014 urban zone). Universe
             = sectors with a priority class (High/Medium/Low) and ≥ 1 valid
             pixel.
  municipio  municipality SHAP field, shap_full_municipality. Universe = every
             sector with ≥ 1 valid pixel, so the priority column gains a fourth
             class, "None" (no priority class in script 12). Sectors whose
             only pixels lie outside the urban zone are flagged `rural_only`
             and reported as a separate block.

Pipeline
  1) Load both pixel-level SHAP fields (shap_full_urban, shap_full_municipality)
  2) Rasterise CD_SETOR on the 30 m grid once, assign every SHAP pixel to a
     sector (same pixel-centre rule as script 09)
  3) Per sector: mean signed SHAP of the modifiable predictors
     (config.ACTIONABLE_PREDICTORS — topography is excluded because no urban
     intervention can change it) + the pixel-majority share as a diagnostic
  4) Dominant driver = argmax of those means. Sectors whose best driver is
     ≤ 0 °C (the sector net-cools on every modifiable predictor) go into the
     "None" driver class instead of being given a heating driver they do not
     have
  5) Cross-tab drivers × priority classes per scope: counts, row %, column %,
     population per cell + Cramér's V
  6) Exclusion tables per scope, with reason, population and area
  7) Map of all UHI pixels (LST > UHI_THRESHOLD °C) and of the largest urban
     cool island (LST < COOL_ISLAND_THRESHOLD °C), in the same style as the
     first panel of the what-if scenarios. The island is searched on the solid
     part of the cool field: water pixels are dropped and a 3×3 opening cuts
     the thin cooling corridors that would otherwise chain separate patches
  8) SHAP of those two pixel groups (urban SHAP field): mean signed
     SHAP per feature, compared side by side as a bar plot
     (base value → Σ mean SHAP → mean predicted LST)

Inputs
  outputs/3_shap_analysis/shap_full_urban_AllPredictors.npz        (07)
  outputs/3_shap_analysis/shap_full_municipality_AllPredictors.npz     (07)
  outputs/4_risk/sectors_LST_SHAP_AllPredictors.parquet            (validation only)
  outputs/4_risk/12_prioritization/sectors_prioritization.parquet
  data/SP_sectors_vulnerability.gpkg

Output → outputs/4_risk/13_dominant_driver/
  sectors_dominant_driver_{urban,municipio}_AllPredictors.parquet  driver + geometry
  sectors_dominant_driver_{urban,municipio}_AllPredictors.csv      attributes only
  crosstab_{counts,row_pct,col_pct,population}_{urban,municipio}.csv
      `population` = people per cell (sum of v0001), with total row/column
  excluded_sectors_{urban,municipio}.csv
  uhi_pixels_urban_AllPredictors.png               UHI pixels + urban cool island
  shap_bar_uhi_vs_cool_island_AllPredictors.png         mean SHAP, both groups
  shap_uhi_vs_cool_island_AllPredictors.csv             the numbers behind it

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
from scipy.stats import chi2_contingency
from scipy.ndimage import (label as label_components, binary_opening,
                           binary_dilation)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from config import (
    MODEL_NAME,
    RASTER_FILES, OUTPUT_DIR, TARGET, SECTORS_GPKG, ACTIONABLE_PREDICTORS, SEED,
    BOUNDARY_PATH, ZONING_PATH, build_water_mask, LABELS_SHORT, NODATA_FILL,
)

# Windows consoles often default to a legacy code page that cannot encode the
# °C / Δ glyphs printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 68)
print("13 — DOMINANT MODIFIABLE DRIVER PER CENSUS SECTOR")
print("=" * 68)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

N_CHECK    = 100          # sectors used in the point-in-polygon validation
NONE_LABEL = "None"
PRIORITY_ORDER = ["High", "Medium", "Low"]   # classes defined by script 12
NO_PRIORITY    = NONE_LABEL                  


UHI_THRESHOLD = 41.90      # °C
COOL_ISLAND_THRESHOLD = 38.27  # °C; cool pixels are below this value


COOL_ISLAND_OPEN_PX    = 3
COOL_ISLAND_GROW_ITERS = 1

SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"
RISK_DIR = OUTPUT_DIR / "4_risk"
OD       = RISK_DIR / "13_dominant_driver"
OD.mkdir(parents=True, exist_ok=True)

NPZ_URBAN        = SHAP_DIR / f"shap_full_urban_{MODEL_NAME}.npz"
NPZ_MUNICIPIO    = SHAP_DIR / f"shap_full_municipality_{MODEL_NAME}.npz"
SECTOR_SHAP_PATH = RISK_DIR / f"sectors_LST_SHAP_{MODEL_NAME}.parquet"
PRIORITY_PATH    = RISK_DIR / "12_prioritization" / "sectors_prioritization.parquet"

for p in (NPZ_URBAN, NPZ_MUNICIPIO, SECTOR_SHAP_PATH, PRIORITY_PATH, SECTORS_GPKG):
    if not Path(p).exists():
        raise FileNotFoundError(
            f"\n  File not found: {p}\n"
            "  Run 07_shap_field.py (SHAP fields), 09 (sector aggregation) "
            "and 12 (prioritisation) first."
        )

print(f"\n  Model        : {MODEL_NAME}")
print(f"  Urban scope  : priority ∈ {PRIORITY_ORDER}")
print(f"  Municipio    : all sectors, priority + '{NO_PRIORITY}' column")
print(f"  Output       : {OD}")


# =============================================================================
#%% 2) SECTORS + REFERENCE GRID
# =============================================================================

print("\nLoading sectors and reference grid ...")
t0 = time.time()

with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_crs       = src.crs
    ref_transform = src.transform
    height, width = src.shape

sectors = gpd.read_file(SECTORS_GPKG)
if sectors.crs != ref_crs:
    sectors = sectors.to_crs(ref_crs)

sector_labels = rasterize(
    ((geom, i + 1) for i, geom in enumerate(sectors.geometry)),
    out_shape=(height, width), transform=ref_transform,
    fill=0, dtype="int32", all_touched=False,
)

n_sec    = len(sectors)
cd_setor = sectors["CD_SETOR"].astype(str).to_numpy()
area_km2 = sectors.geometry.area.to_numpy() / 1e6
pop      = sectors["v0001"].to_numpy()

print(f"  Sectors      : {n_sec:,}")
print(f"  Grid         : {height}×{width} px @ {abs(ref_transform.a):.0f} m  "
      f"({time.time() - t0:.1f}s)")


# =============================================================================
#%% 3) PRIORIDADE (script 12)
# =============================================================================

_pr = pd.read_parquet(PRIORITY_PATH,
                      columns=["CD_SETOR", "priority", "UHI_pixels", "LST_max"])
_pr["CD_SETOR"] = _pr["CD_SETOR"].astype(str)
_pr = _pr.set_index("CD_SETOR").reindex(cd_setor)
if _pr["priority"].isna().any():
    raise RuntimeError("Sectors without a priority class after the join "
                       "— script 12 and the sector file are out of sync.")

priority    = _pr["priority"].to_numpy()
prio_uhi    = _pr["UHI_pixels"].to_numpy()
prio_lstmax = _pr["LST_max"].to_numpy()
del _pr
gc.collect()

has_prio = np.isin(priority, PRIORITY_ORDER)
print("  Priority     : " + " | ".join(
    f"{c} {int((priority == c).sum()):,}" for c in PRIORITY_ORDER)
    + f" | no class {int((~has_prio).sum()):,}")


# =============================================================================
#%% 4) LOAD ONE SHAP FIELD
# =============================================================================

def load_field(path, label):
    """SHAP pixels of one scope, NaN rows (water/nodata) dropped."""
    t0 = time.time()
    with np.load(path, allow_pickle=True) as d:
        field = {
            "shap":     d["shap_vals"],
            "rows":     d["rows"],
            "cols":     d["cols"],
            "lst":      d["lst"].astype("float64"),
            "features": [str(f) for f in d["feature_names"]],
            "base":     float(d["base_value"]),
        }
    ok = np.isfinite(field["shap"]).all(axis=1) & np.isfinite(field["lst"])
    n_drop = int((~ok).sum())
    if n_drop:
        for k in ("shap", "rows", "cols", "lst"):
            field[k] = field[k][ok]
    print(f"  {label:<10s} {len(field['rows']):>9,} px  "
          f"(dropped {n_drop:,} NaN)  {time.time() - t0:.1f}s")
    return field


# =============================================================================
#%% 5) AGGREGATION + DOMINANT CLASS
# =============================================================================

def aggregate(field):
    """Mean signed SHAP, pixel-majority share and mean LST per sector."""
    sid      = sector_labels[field["rows"], field["cols"]].astype("int64")
    cnt      = np.bincount(sid, minlength=n_sec + 1)
    has      = cnt[1:] > 0
    denom    = np.maximum(cnt[1:], 1)
    sid_in   = sid[sid > 0]
    shap_in  = field["shap"][sid > 0]
    act_idx  = [field["features"].index(f) for f in act_names]

    mean_shap = {}
    for fname, fi in zip(act_names, act_idx):
        tot = np.bincount(sid_in, weights=shap_in[:, fi].astype("float64"),
                          minlength=n_sec + 1)[1:]
        vals = tot / denom
        vals[~has] = np.nan
        mean_shap[fname] = vals

    argmax_act = np.argmax(shap_in[:, act_idx], axis=1).astype("int64")
    comb_act   = np.bincount(sid_in * n_act + argmax_act,
                             minlength=(n_sec + 1) * n_act).reshape(n_sec + 1, n_act)
    share      = comb_act[1:] / denom[:, None]
    share[~has] = np.nan

    lst_tot  = np.bincount(sid_in, weights=field["lst"][sid > 0],
                           minlength=n_sec + 1)[1:]
    lst_mean = lst_tot / denom
    lst_mean[~has] = np.nan

    n_out = int((sid == 0).sum())
    return {"n_px": cnt[1:], "has": has, "mean_shap": mean_shap,
            "share": share, "lst_mean": lst_mean, "n_out": n_out}


def classify(agg):
    """argmax of the mean modifiable SHAP; ≤ 0 °C → no heating driver."""
    M   = np.column_stack([agg["mean_shap"][f] for f in act_names])
    has = agg["has"]

    dom_idx = np.full(n_sec, -1, dtype="int64")
    dom_idx[has] = np.argmax(M[has], axis=1)

    dom_val = np.full(n_sec, np.nan)
    dom_val[has] = M[has][np.arange(int(has.sum())), dom_idx[has]]

    driver   = np.full(n_sec, NONE_LABEL, dtype=object)
    positive = has & (dom_val > 0)
    driver[positive] = [act_names[i] for i in dom_idx[positive]]
    return driver, dom_val, int(has.sum() - positive.sum())


def build_table(agg, driver, dom_val):
    tab = pd.DataFrame({
        "CD_SETOR": cd_setor,
        "n_px":     agg["n_px"],
        "area_km2": area_km2,
        "pop":      pop,
        "lst_mean": agg["lst_mean"],
        "driver":   driver,
        "dominant_mean_shap": dom_val,
        "priority": priority,
        "uhi_pixels": prio_uhi,
        "lst_max":    prio_lstmax,
    })
    for i, f in enumerate(act_names):
        tab[f"mean_shap_{f}"] = agg["mean_shap"][f]
        tab[f"share_{f}"]     = agg["share"][:, i]
    return tab


def make_crosstab(frame, columns, weight=None):
    if weight is None:
        ct = pd.crosstab(frame["driver"], frame["priority"])
    else:
        ct = pd.crosstab(frame["driver"], frame["priority"],
                         values=frame[weight], aggfunc="sum")
    return ct.reindex(index=DRIVER_ORDER, columns=columns).fillna(0)


def cramers_v(counts):
    arr = counts.loc[counts.sum(axis=1) > 0, counts.sum(axis=0) > 0].to_numpy()
    n = arr.sum()
    k = min(arr.shape) - 1
    if n == 0 or k <= 0:
        return float("nan"), float("nan")
    chi2, p, _, _ = chi2_contingency(arr)
    return float(np.sqrt(chi2 / (n * k))), float(p)


def print_crosstab(ct, title, columns):
    print("\n" + "-" * 68)
    print(title)
    print("-" * 68)
    print(f"  {'driver':<18}" + "".join(f"{c:>10}" for c in columns)
          + f"{'total':>10}")
    for d in DRIVER_ORDER:
        row = ct.loc[d]
        print(f"  {d:<18}" + "".join(f"{int(row[c]):>10,}" for c in columns)
              + f"{int(row.sum()):>10,}")
    print(f"  {'total':<18}"
          + "".join(f"{int(ct[c].sum()):>10,}" for c in columns)
          + f"{int(ct.to_numpy().sum()):>10,}")

    v, p = cramers_v(ct)
    print(f"\n  Cramér's V = {v:.3f}  (p = {p:.2e})")

    row_pct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100
    col_pct = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1) * 100
    print("\n  Row % (driver composition, each row sums to 100%):")
    print(f"  {'driver':<18}" + "".join(f"{c:>10}" for c in columns))
    for d in DRIVER_ORDER:
        print(f"  {d:<18}"
              + "".join(f"{row_pct.loc[d, c]:>9.1f}%" for c in columns))
    print("\n  Column % (share of each priority class):")
    print(f"  {'driver':<18}" + "".join(f"{c:>10}" for c in columns))
    for d in DRIVER_ORDER:
        print(f"  {d:<18}"
              + "".join(f"{col_pct.loc[d, c]:>9.2f}%" for c in columns))
    return row_pct, col_pct, v


def export_scope(scope, tab, inscope, ct, row_pct, col_pct, pop_ct, excluded):
    out_cols = (["CD_SETOR", "priority", "driver", "dominant_mean_shap", "n_px",
                 "area_km2", "pop", "lst_mean", "uhi_pixels", "lst_max"]
                + [f"mean_shap_{d}" for d in act_names]
                + [f"share_{d}" for d in act_names]
                + (["rural_only"] if "rural_only" in tab.columns else []))
    out = tab.loc[inscope, out_cols].copy()
    out["driver"] = pd.Categorical(out["driver"], categories=DRIVER_ORDER,
                                   ordered=True)

    geo = sectors.loc[inscope, "geometry"].reset_index(drop=True)
    gdf = gpd.GeoDataFrame(out.reset_index(drop=True), geometry=geo, crs=ref_crs)

    pq  = OD / f"sectors_dominant_driver_{scope}_{MODEL_NAME}.parquet"
    csv = OD / f"sectors_dominant_driver_{scope}_{MODEL_NAME}.csv"
    gdf.to_parquet(pq, index=False)
    out.to_csv(csv, index=False, encoding="utf-8-sig")
    names = [pq.name, csv.name]

    for data, kind in ((ct, "counts"), (row_pct, "row_pct"),
                       (col_pct, "col_pct"), (pop_ct, "population")):
        p = OD / f"crosstab_{kind}_{scope}.csv"
        data.round(3).to_csv(p, encoding="utf-8-sig")
        names.append(p.name)

    ex_path = OD / f"excluded_sectors_{scope}.csv"
    excluded.to_csv(ex_path, index=False, encoding="utf-8-sig")
    names.append(ex_path.name)

    print(f"\n  {len(gdf):,} sectors exported (EPSG {ref_crs.to_string()})")
    for n in names:
        print(f"    {n}")


# =============================================================================
#%% 6) FIELDS SHAP + FEATURES
# =============================================================================

print("\nLoading pixel-level SHAP fields ...")

fields = {"urban": load_field(NPZ_URBAN, "urban"),
          "municipio": load_field(NPZ_MUNICIPIO, "municipio")}

feature_names = fields["urban"]["features"]
if fields["municipio"]["features"] != feature_names:
    raise RuntimeError("The two SHAP fields were built from different features: "
                       f"{feature_names} vs {fields['municipio']['features']}")

act_names = [f for f in feature_names if f in ACTIONABLE_PREDICTORS]
n_act     = len(act_names)
missing   = [f for f in ACTIONABLE_PREDICTORS if f not in feature_names]
if missing:
    raise RuntimeError(f"ACTIONABLE_PREDICTORS not in the SHAP field: {missing}")

DRIVER_ORDER = act_names + [NONE_LABEL]

print(f"  SHAP features: {feature_names}")
print(f"  Modifiable   : {act_names}")
print(f"  Base value   : {fields['urban']['base']:.2f} °C")


# =============================================================================
#%% 7) PIXEL → SECTOR VALIDATION (point-in-polygon)
# =============================================================================

print(f"\nValidating pixel→sector assignment (point-in-polygon, "
      f"{N_CHECK} sectors) ...")

_f    = fields["urban"]
sid_v = sector_labels[_f["rows"], _f["cols"]]
cnt_v = np.bincount(sid_v, minlength=n_sec + 1)
has_v = cnt_v[1:] > 0

px_x = ref_transform.c + (_f["cols"] + 0.5) * ref_transform.a
px_y = ref_transform.f + (_f["rows"] + 0.5) * ref_transform.e

rng    = np.random.default_rng(SEED)
sample = rng.choice(np.flatnonzero(has_v), min(N_CHECK, int(has_v.sum())),
                    replace=False)
mismatch = total = 0
for i in sample:
    geom = sectors.geometry.values[i]
    minx, miny, maxx, maxy = geom.bounds
    in_bbox = (px_x >= minx) & (px_x <= maxx) & (px_y >= miny) & (px_y <= maxy)
    n_vec    = int(contains_xy(geom, px_x[in_bbox], px_y[in_bbox]).sum())
    mismatch += abs(n_vec - int(cnt_v[i + 1]))
    total    += n_vec

rate = mismatch / max(total, 1) * 100
print(f"  Mismatched pixels  : {mismatch:,} / {total:,} ({rate:.3f}%)")
if rate > 0.5:
    raise RuntimeError(
        "Pixel→sector assignment disagrees with a direct point-in-polygon "
        f"count ({rate:.3f}%). Rasterisation and geometry are out of sync."
    )


print("\nComparing with sectors_LST_SHAP (script 09) ...")
ref = pd.read_parquet(
    SECTOR_SHAP_PATH,
    columns=["CD_SETOR", "n_px"] + [f"shap_mean_{f}" for f in act_names],
)
ref["CD_SETOR"] = ref["CD_SETOR"].astype(str)

val = pd.DataFrame({"CD_SETOR": cd_setor, "n_px": cnt_v[1:]})
for f in act_names:
    tot = np.bincount(sid_v, weights=_f["shap"][:, _f["features"].index(f)]
                      .astype("float64"), minlength=n_sec + 1)[1:]
    mean_f = tot / np.maximum(cnt_v[1:], 1)
    mean_f[cnt_v[1:] == 0] = np.nan
    val[f"shap_mean_{f}"] = mean_f
val = val.merge(ref, on="CD_SETOR", suffixes=("", "_ref"), validate="one_to_one")

n_px_diff = int(np.abs(val["n_px"] - val["n_px_ref"]).max())
shap_diff = float(np.nanmax([
    np.abs(val[f"shap_mean_{f}"] - val[f"shap_mean_{f}_ref"]).max()
    for f in act_names
]))
print(f"  max |Δn_px|        : {n_px_diff:,} px "
      f"({int((val['n_px'] != val['n_px_ref']).sum()):,} sectors differ)")
print(f"  max |Δmean SHAP|   : {shap_diff:.2e} °C")

stale = SECTOR_SHAP_PATH.stat().st_mtime < NPZ_URBAN.stat().st_mtime
if n_px_diff == 0 and shap_diff <= 1e-3:
    print("  OK — identical pixel assignment and aggregation")
elif stale:
    print("  WARNING — that reference predates the current SHAP field. "
          "Differences are expected; the geometric check above is authoritative.")
else:
    raise RuntimeError(
        "Recomputed sector aggregation disagrees with a newer script-09 "
        f"output (n_px {n_px_diff}, mean SHAP {shap_diff:.3e})."
    )

del _f, sid_v, cnt_v, has_v, px_x, px_y, ref, val
gc.collect()


# =============================================================================
#%% 8) SCOPES — AGGREGATION, CROSSTAB, EXPORT
# =============================================================================

urban_npx = None
summary   = []

for scope in ("urban", "municipio"):
    print("\n" + "=" * 68)
    print(f"SCOPE — {scope.upper()}")
    print("=" * 68)

    agg = aggregate(fields[scope])
    driver, dom_val, n_cooling = classify(agg)
    tab = build_table(agg, driver, dom_val)

    has_px = agg["n_px"] > 0
    if scope == "urban":
        urban_npx = agg["n_px"].copy()
        columns   = list(PRIORITY_ORDER)
        inscope   = has_prio & has_px
        universe  = (f"priority ∈ {PRIORITY_ORDER} AND ≥ 1 SHAP pixel "
                     "(no size floor)")
    else:
        columns   = list(PRIORITY_ORDER) + [NO_PRIORITY]
        inscope   = has_px
        universe  = "every sector with ≥ 1 SHAP pixel (no size floor)"
        tab["rural_only"] = has_px & (urban_npx == 0)

    print(f"\nUniverse: {universe}")
    print(f"  Pixels assigned   : {int(agg['n_px'].sum()):,} "
          f"({agg['n_out']:,} outside any sector)")
    print(f"  Sectors in scope  : {int(inscope.sum()):,}")
    print(f"  Excluded          : {int((~inscope).sum()):,}")
    print(f"  Net cooling       : {n_cooling:,} sectors with pixels, "
          f"{int(((driver == NONE_LABEL) & inscope).sum()):,} in scope")

    sub     = tab.loc[inscope]
    ct      = make_crosstab(sub, columns)
    pop_ct  = make_crosstab(sub, columns, weight="pop")
    row_pct, col_pct, v = print_crosstab(
        ct, f"CROSS-TAB — dominant driver × priority "
            f"(N = {len(sub):,} sectors, scope = {scope})", columns)

    pop_col_pct = pop_ct.div(pop_ct.sum(axis=0).replace(0, np.nan), axis=1) * 100
    print("\n  Population per cell (% of the priority class):")
    print(f"  {'driver':<18}" + "".join(f"{c:>10}" for c in columns))
    for d in DRIVER_ORDER:
        print(f"  {d:<18}"
              + "".join(f"{pop_col_pct.loc[d, c]:>9.1f}%" for c in columns))

    # ── Population-weighted crosstab (people, not sectors) ─────────────────
    # Same driver × priority grid, but summing v0001 instead of counting
    # sectors: each cell is how many people live in sectors of that driver
    # within that priority class.
    pop_tot = pop_ct.copy()
    pop_tot["total"] = pop_tot.sum(axis=1)
    pop_tot.loc["total"] = pop_tot.sum(axis=0)

    print("\n  Population per cell (people) — same cross-tab, summed over sectors:")
    print(f"  {'driver':<18}" + "".join(f"{c:>12}" for c in columns)
          + f"{'total':>12}")
    for d in DRIVER_ORDER:
        print(f"  {d:<18}"
              + "".join(f"{pop_tot.loc[d, c]:>12,.0f}" for c in columns)
              + f"{pop_tot.loc[d, 'total']:>12,.0f}")
    print(f"  {'total':<18}"
          + "".join(f"{pop_tot.loc['total', c]:>12,.0f}" for c in columns)
          + f"{pop_tot.loc['total', 'total']:>12,.0f}")

    pop_row_pct = pop_ct.div(pop_ct.sum(axis=1).replace(0, np.nan), axis=0) * 100
    print("\n  Population row % (how each driver's people split across classes):")
    print(f"  {'driver':<18}" + "".join(f"{c:>10}" for c in columns))
    for d in DRIVER_ORDER:
        print(f"  {d:<18}"
              + "".join(f"{pop_row_pct.loc[d, c]:>9.1f}%" for c in columns))

    share_cols = [f"share_{d}" for d in act_names]
    majority = sub[share_cols].idxmax(axis=1).str.replace("share_", "", regex=False)
    agree = (majority.to_numpy() == sub["driver"].to_numpy()).mean() * 100
    print(f"\n  Mean-SHAP class vs pixel-majority agreement: {agree:.1f}% of sectors")

    if scope == "urban":
        no_prio, no_px = ~has_prio, ~has_px
        reason = np.select(
            [no_prio & ~no_px, no_px & ~no_prio, no_prio & no_px],
            ["no priority class",
             "no valid SHAP pixel",
             "no priority class + no valid SHAP pixel"],
            default="",
        )
        labels = ["no priority class", "no valid SHAP pixel",
                  "no priority class + no valid SHAP pixel"]
    else:
        reason = np.where(~has_px, "no valid SHAP pixel in the municipality", "")
        labels = ["no valid SHAP pixel in the municipality"]

    excluded = (tab.loc[~inscope, ["CD_SETOR", "n_px", "area_km2", "pop",
                                   "priority"]].reset_index(drop=True))
    excluded.insert(1, "reason", reason[~inscope])

    print("\n" + "-" * 68)
    print(f"EXCLUDED SECTORS — {scope}")
    print("-" * 68)
    for label in labels:
        k = int((excluded["reason"] == label).sum())
        print(f"  {label:<52s}: {k:>7,}")
    print(f"  {'total':<52s}: {len(excluded):>7,}")

    print("\nEXPORT")
    export_scope(scope, tab, inscope, ct, row_pct, col_pct, pop_tot, excluded)

    summary.append({"scope": scope, "n": len(sub), "v": v,
                    "none": int((sub["driver"] == NONE_LABEL).sum()),
                    "excluded": len(excluded), "ct": ct, "columns": columns})

    del agg, tab, sub, ct, pop_ct, row_pct, col_pct, pop_col_pct, excluded
    gc.collect()


# =============================================================================
#%% 9) MAP — UHI PIXELS + LARGEST URBAN COOL ISLAND
# =============================================================================

print("\n" + "=" * 68)
print(f"UHI + URBAN COOL ISLAND MAP")
print(f"UHI: LST > {UHI_THRESHOLD:.2f} °C | "
      f"cool island: LST < {COOL_ISLAND_THRESHOLD:g} °C (water excluded)")
print("=" * 68)

with rasterio.open(RASTER_FILES[TARGET]) as src:
    lst_full = src.read(1).astype("float32")
    lst_nodata = src.nodata
lst_valid = np.isfinite(lst_full)
if lst_nodata is not None:
    lst_valid &= lst_full != lst_nodata
lst_hot = lst_valid & (lst_full > UHI_THRESHOLD)
lst_cool = lst_valid & (lst_full < COOL_ISLAND_THRESHOLD)

# Water (MNDWI > WATER_MNDWI_THRESH) is excluded from the cool mask
water_mask = build_water_mask(ref_crs, ref_transform, (height, width))
lst_cool &= ~water_mask

# Restrict the cool-island search to valid urban-scope SHAP pixels, then use
# 8-connectivity so pixels touching at a corner belong to the same component.
urban_domain = np.zeros((height, width), dtype=bool)
urban_domain[fields["urban"]["rows"], fields["urban"]["cols"]] = True
cool_candidates = lst_cool & urban_domain

struct8 = np.ones((3, 3), dtype=np.uint8)
struct_open = np.ones((COOL_ISLAND_OPEN_PX, COOL_ISLAND_OPEN_PX), dtype=np.uint8)
core = binary_opening(cool_candidates, structure=struct_open)
if not core.any():          # If nothing survives the opening, keep the raw mask
    core = cool_candidates
    print(f"  WARNING — no cool core after the {COOL_ISLAND_OPEN_PX}×"
          f"{COOL_ISLAND_OPEN_PX} opening; using the raw mask")

if core.any():
    components, n_components = label_components(core, structure=struct8)
    component_sizes = np.bincount(components.ravel())[1:]
    largest_core = components == int(np.argmax(component_sizes)) + 1
    n_core = int(component_sizes.max())

    # Grow the core back inside the cool mask only
    cool_island = largest_core
    for _ in range(COOL_ISLAND_GROW_ITERS):
        cool_island = binary_dilation(cool_island, structure=struct8,
                                      mask=cool_candidates)
else:
    n_components, n_core = 0, 0
    largest_core = np.zeros((height, width), dtype=bool)
    cool_island  = np.zeros((height, width), dtype=bool)
n_cool_island = int(cool_island.sum())

print(f"  Water excluded from cool mask: "
      f"{int((water_mask & urban_domain).sum()):,} px in the urban domain")
print(f"  Urban cool island: {n_cool_island:,} px "
      f"(< {COOL_ISLAND_THRESHOLD:g} °C, no water; "
      f"{n_components:,} cool cores)")
print(f"    core after {COOL_ISLAND_OPEN_PX}×{COOL_ISLAND_OPEN_PX} opening : "
      f"{n_core:,} px  →  regrown {n_cool_island:,} px after "
      f"{COOL_ISLAND_GROW_ITERS} dilation steps "
      f"({COOL_ISLAND_GROW_ITERS * 30} m max)")
del lst_cool, cool_candidates, urban_domain, water_mask
del core, largest_core, struct8, struct_open
del lst_full
gc.collect()

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != ref_crs:
    boundary = boundary.to_crs(ref_crs)
_zoning = gpd.read_file(ZONING_PATH)
if _zoning.crs != ref_crs:
    _zoning = _zoning.to_crs(ref_crs)
urban_zone = _zoning[_zoning["nm_perimetro_divisao_pde"] == "Zona Urbana"]
del _zoning
gc.collect()

left, top = ref_transform.c, ref_transform.f
right = left + width * ref_transform.a
bottom = top + height * ref_transform.e
extent = (left, right, bottom, top)

bx0, by0, bx1, by1 = boundary.total_bounds
pad = 0.02 * max(bx1 - bx0, by1 - by0)
xlim = (bx0 - pad, bx1 + pad)
ylim = (by0 - pad, by1 + pad)

# Figure size derived from the map aspect ratio → no white bands
map_aspect = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])   # height / width
PANEL_W = 5.6                     # inches (map width)
EXTRA_H = 1.5                     # title + horizontal colorbar

domain = np.zeros((height, width), dtype=bool)
domain[fields["urban"]["rows"], fields["urban"]["cols"]] = True
hot   = domain & lst_hot
cool  = domain & cool_island
n_hot = int(hot.sum())
n_dom = int(domain.sum())
print(f"\n  analysis {n_dom:,} px | UHI {n_hot:,} px "
      f"({n_hot / max(n_dom, 1) * 100:.1f}%)")

map_values = hot.astype("uint8")
map_values[cool] = 2
cmap = ListedColormap(["#e0e0e0", "#8c2d04", "#2166ac"])
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
fig, ax = plt.subplots(1, 1,
                       figsize=(PANEL_W, PANEL_W * map_aspect + EXTRA_H),
                       layout="constrained")
im = ax.imshow(map_values, cmap=cmap, norm=norm, extent=extent,
               interpolation="nearest")
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.7, zorder=5)
urban_zone.boundary.plot(ax=ax, edgecolor="#333333", linewidth=0.6,
                         linestyle="--", zorder=5)
ax.set_title("UHI pixels + urban cool island",
             fontsize=10.5, fontweight="bold")
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_aspect("equal", adjustable="box")
ax.axis("off")
cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.02,
                    fraction=0.05, shrink=0.9)
cbar.set_ticks([0, 1, 2])
cbar.set_ticklabels([
    "other pixels",
    f"UHI > {UHI_THRESHOLD:.2f} °C",
    f"Urban Cool Island < {COOL_ISLAND_THRESHOLD:g} °C",
])
cbar.ax.tick_params(labelsize=7)

png = OD / f"uhi_pixels_urban_{MODEL_NAME}.png"
fig.savefig(png, dpi=160, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print(f"  {png.name}")

del boundary, urban_zone, domain, hot, cool, map_values
gc.collect()


# =============================================================================
#%% 10) SHAP — UHI PIXELS vs LARGEST COOL ISLAND
# =============================================================================

print("\n" + "=" * 68)
print("SHAP — UHI PIXELS vs URBAN COOL ISLAND")
print("=" * 68)

_f = fields["urban"]
shap_u = _f["shap"]
rows_u, cols_u = _f["rows"], _f["cols"]
base_value = float(_f["base"])

groups = {
    "UHI": {
        "mask":  lst_hot[rows_u, cols_u],
        "title": f"UHI pixels (LST > {UHI_THRESHOLD:.2f} °C)",
        "color": "#d62728",
    },
    "cool": {
        "mask":  cool_island[rows_u, cols_u],
        "title": (f"Urban cool island "
                  f"(LST < {COOL_ISLAND_THRESHOLD:g} °C)"),
        "color": "#2166ac",
    },
}

for key, g in groups.items():
    m = g["mask"]
    g["n"] = int(m.sum())
    if g["n"] == 0:
        raise RuntimeError(f"No SHAP pixel in group '{key}' — the map and the "
                           "SHAP field are out of sync.")
    g["mean_shap"] = shap_u[m].mean(axis=0, dtype="float64")
    g["mean_abs"]  = np.abs(shap_u[m]).mean(axis=0, dtype="float64")
    g["lst_mean"]  = float(_f["lst"][m].mean())
    g["pred"]      = base_value + float(g["mean_shap"].sum())
    print(f"\n  {g['title']}")
    print(f"    pixels {g['n']:>9,} | mean LST {g['lst_mean']:>6.2f} °C | "
          f"base + Σ SHAP {g['pred']:.2f} °C | Δ {g['pred'] - g['lst_mean']:+.3f}")
del _f
gc.collect()

# Mean covariate value in each group, same convention as script 04 / 07b_shap_figures
print("\nAveraging the covariates over each group ...")
with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_shape = src.shape

feat_mean = {key: {} for key in groups}
for fn in feature_names:
    with rasterio.open(RASTER_FILES[fn]) as src:
        if src.shape != ref_shape:
            raise RuntimeError(f"{fn}: shape {src.shape} differs from the LST "
                               f"grid {ref_shape}")
        arr = src.read(1).astype("float32")
    fill = NODATA_FILL.get(fn)
    if fill is not None:
        arr[~np.isfinite(arr)] = fill
    v = arr[rows_u, cols_u]
    for key, g in groups.items():
        sel = g["mask"] & np.isfinite(v)
        feat_mean[key][fn] = float(v[sel].mean()) if sel.any() else float("nan")
    print(f"  {fn:<18s} UHI {feat_mean['UHI'][fn]:>10.3f} | "
          f"cool {feat_mean['cool'][fn]:>10.3f}")
    del arr, v
gc.collect()

order    = np.argsort(groups["UHI"]["mean_shap"])[::-1]
names_labels = [LABELS_SHORT.get(feature_names[i], feature_names[i])
            for i in order]
ypos     = np.arange(len(order))


# ── Bar plot: mean SHAP of each group side by side ──────────────────────────
print("\nPlotting ...")
lim = max(np.abs(np.concatenate([groups["UHI"]["mean_shap"],
                                 groups["cool"]["mean_shap"]])))
lim *= 1.55          # headroom for the "SHAP (mean value)" labels
dx = 0.015 * lim

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True,
                         layout="constrained")
for ax, key in zip(axes, ("UHI", "cool")):
    g = groups[key]
    vals = g["mean_shap"][order]
    ax.barh(ypos, vals,
            color=[("#d62728" if v >= 0 else "steelblue") for v in vals],
            alpha=0.9)
    for k, i in enumerate(order):
        v = float(g["mean_shap"][i])
        label = f"{v:+.3f} ({feat_mean[key][feature_names[i]]:.2f})"
        ax.text(v + dx if v >= 0 else v - dx, k, label, va="center",
                ha="left" if v >= 0 else "right", fontsize=6.8)
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Mean SHAP (°C)  —  label: mean SHAP (mean predictor value)",
                  fontsize=8)
    ax.set_title(f"{g['title']}\nn = {g['n']:,} px | "
                 f"mean LST = {g['lst_mean']:.2f} °C",
                 fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    ax.tick_params(labelsize=8)

axes[0].set_yticks(ypos)
axes[0].set_yticklabels(names_labels, fontsize=8)
axes[0].set_ylim(len(order) - 0.5, -0.5)

png = OD / f"shap_bar_uhi_vs_cool_island_{MODEL_NAME}.png"
fig.savefig(png, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"  {png.name}")

# ── Table: contributions per feature and per group ─────────────────────────
shap_tab = pd.DataFrame({
    "feature":                  feature_names,
    "mean_shap_uhi":            groups["UHI"]["mean_shap"],
    "mean_shap_cool_island":    groups["cool"]["mean_shap"],
    "delta_uhi_minus_cool":     (groups["UHI"]["mean_shap"]
                                 - groups["cool"]["mean_shap"]),
    "mean_abs_uhi":             groups["UHI"]["mean_abs"],
    "mean_abs_cool_island":     groups["cool"]["mean_abs"],
    "mean_value_uhi":           [feat_mean["UHI"][f] for f in feature_names],
    "mean_value_cool_island":   [feat_mean["cool"][f] for f in feature_names],
}).sort_values("mean_shap_uhi", ascending=False)
csv_shap = OD / f"shap_uhi_vs_cool_island_{MODEL_NAME}.csv"
num_cols = shap_tab.select_dtypes(include="number").columns
shap_tab[num_cols] = shap_tab[num_cols].round(4)
shap_tab.to_csv(csv_shap, index=False, encoding="utf-8-sig")
print(f"  {csv_shap.name}")

print("\n" + "-" * 68)
print("MEAN SHAP (°C) — UHI vs COOL ISLAND")
print("-" * 68)
print(f"  {'feature':<18s}{'UHI':>10s}{'cool':>10s}{'Δ':>10s}"
      f"{'|UHI|':>10s}{'|cool|':>10s}")
for i in order:
    print(f"  {feature_names[i]:<18s}{groups['UHI']['mean_shap'][i]:>+10.3f}"
          f"{groups['cool']['mean_shap'][i]:>+10.3f}"
          f"{groups['UHI']['mean_shap'][i] - groups['cool']['mean_shap'][i]:>+10.3f}"
          f"{groups['UHI']['mean_abs'][i]:>10.3f}"
          f"{groups['cool']['mean_abs'][i]:>10.3f}")
print(f"  {'Σ':<18s}{groups['UHI']['mean_shap'].sum():>+10.3f}"
      f"{groups['cool']['mean_shap'].sum():>+10.3f}")

group_summary = {k: (g["n"], g["lst_mean"], g["pred"])
                 for k, g in groups.items()}
del lst_hot, cool_island, shap_u, groups, feat_mean
gc.collect()


# =============================================================================
#%% 11) RURAL-ONLY SUBSET (municipality scope)
# =============================================================================

print("\n" + "=" * 68)
print("RURAL-ONLY SECTORS — pixels outside the urban zone only")
print("=" * 68)

_mcols = summary[1]["columns"]
_rural = pd.read_parquet(
    OD / f"sectors_dominant_driver_municipio_{MODEL_NAME}.parquet",
    columns=["CD_SETOR", "priority", "driver", "n_px", "pop", "area_km2",
             "rural_only"],
)
_rural = _rural[_rural["rural_only"]]

if len(_rural):
    print(f"\n  Sectors       : {len(_rural):,}")
    print(f"  Population    : {_rural['pop'].sum():,.0f}")
    print(f"  Area          : {_rural['area_km2'].sum():,.1f} km²")
    print(f"  Median pixels : {_rural['n_px'].median():.0f}")

    ct_r = (pd.crosstab(_rural["driver"], _rural["priority"])
            .reindex(index=DRIVER_ORDER, columns=_mcols).fillna(0))
    print(f"\n  {'driver':<18}" + "".join(f"{c:>10}" for c in _mcols)
          + f"{'total':>10}")
    for d in DRIVER_ORDER:
        row = ct_r.loc[d]
        print(f"  {d:<18}" + "".join(f"{int(row[c]):>10,}" for c in _mcols)
              + f"{int(row.sum()):>10,}")

    print("\n  Top drivers in rural-only sectors:")
    for d, k in _rural["driver"].value_counts().head(5).items():
        print(f"    {d:<18s}: {k:>5,}  ({k / len(_rural) * 100:>5.1f}%)")
else:
    print("  none")

del _rural
gc.collect()


# =============================================================================
#%% RESUMO
# =============================================================================

print("\n" + "=" * 68)
print("SUMMARY — 13_dominant_driver.py")
print("=" * 68)
print(f"  Model                 : {MODEL_NAME}")
print(f"  Modifiable predictors : {', '.join(act_names)}")

for s in summary:
    print(f"\n  [{s['scope']}]")
    print(f"    Sectors in scope    : {s['n']:,}")
    print(f"    Excluded            : {s['excluded']:,}")
    print(f"    {NONE_LABEL + ' (no heating driver)':<20}: {s['none']:,}")
    for c in s["columns"]:
        col = s["ct"][c]
        if col.sum():
            print(f"    Top driver {c:<8s}: {col.idxmax()} "
                  f"({int(col[col.idxmax()]):,} / {int(col.sum()):,})")
    print(f"    Cramér's V          : {s['v']:.3f}")

print(f"\n  UHI pixels (LST > {UHI_THRESHOLD:.2f} °C): {n_hot:,} "
      f"in the urban zone ({n_hot / n_dom * 100:.2f}%)")

print(f"\n  SHAP groups:")
for key, (n, lst_g, pred_g) in group_summary.items():
    label = "UHI" if key == "UHI" else "cool island"
    print(f"    {label:<12s}: {n:>9,} px | mean LST {lst_g:>6.2f} °C | "
          f"predicted {pred_g:.2f} °C")

print(f"\n  Output                : {OD}")
print("=" * 68 + "\n")
