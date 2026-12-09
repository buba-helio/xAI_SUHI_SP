# -*- coding: utf-8 -*-
"""
12 — Prioritisation map: UHI pixels x social vulnerability
===========================================================
Flags every census sector on three binary parameters and turns the combination
into a four-class priority layer.

Parameters
  P1  UHI_pixels   1 if AT LEAST ONE pixel of the sector has LST > THRESHOLD_C.
                   Pixels are taken from the whole LST raster (rural included),
                   assigned to the sector that contains their centre. Water and
                   nodata pixels are ignored.
  P2  vuln_demo_50 1 if the sector is in the most vulnerable demographic 50%.
  P3  vuln_econ_50 1 if the sector is in the most vulnerable economic 50%.

Priority
  High   (red)    P1 and P2 and P3
  Medium (orange) P1 and exactly one of P2/P3
  Low    (yellow) P1 alone  OR  P2 and P3 with no UHI pixel
  None   (grey)   everything else (no flags, or a single social flag without UHI)

Input
  data/SP_sectors_vulnerability.gpkg          (layer: vulnerability)
  data/00_SaoPaulo_Mean_ST_2022-2026.tif        (LST, °C, 30 m)
  data/geoportal_pde2014_v_zu_zr_01a_map_v2.geojson   (urban perimeter)
  data/SaoPaulo_City_Boundary_UTM23S.shp              (municipal boundary)

Output → outputs/4_risk/12_prioritization/
  mapa_priorizacao_uhi_vuln.png
  sectors_prioritization.parquet     (flags + priority, geometry)
  sectors_prioritization.csv         (attributes only)
  priority_sectors_population.csv (sectors + population per class)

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
from rasterio.features import rasterize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import (
    RASTER_FILES, BOUNDARY_PATH, ZONING_PATH, SECTORS_GPKG,
    OUTPUT_DIR, TARGET,
)

# Windows consoles often default to a legacy code page that cannot encode the
# glyphs used below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 65)
print("12 — PRIORITISATION: UHI PIXELS x SOCIAL VULNERABILITY")
print("=" * 65)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

THRESHOLD_C = 41.9                    
MAP_CRS     = "EPSG:32723"            # UTM 23S, metric
DPI         = 300
FIG_W       = 7.4                     

URBAN_FIELD = "nm_perimetro_divisao_pde"
URBAN_VALUE = "Zona Urbana"

PRIORITY = [
    ("High",   "#c0392b"),   # red
    ("Medium", "#e67e22"),   # orange
    ("Low",    "#f1c40f"),   # yellow
    ("None",   "#dcdcdc"),   # light grey
]
PRIORITY_COLOR = dict(PRIORITY)

# Rural area hatch: same light grey as the no-priority class
RURAL_COLOR = PRIORITY_COLOR["None"]
RURAL_HATCH = "////"
plt.rcParams["hatch.linewidth"] = 0.8

PRIORITY_LABEL = {
    "High":   "UHI + demographic + economic vulnerability",
    "Medium": "UHI + one social vulnerability",
    "Low":    "UHI only, or both social vulnerabilities without UHI",
    "None":   "No priority",
}
TEXT_COLOR = {"High": "white", "Medium": "white", "Low": "0.15", "None": "0.35"}

OD = OUTPUT_DIR / "4_risk" / "12_prioritization"
OD.mkdir(parents=True, exist_ok=True)

for p in (SECTORS_GPKG, RASTER_FILES[TARGET], BOUNDARY_PATH, ZONING_PATH):
    if not Path(p).exists():
        raise FileNotFoundError(f"\n  File not found: {p}")

print(f"\n  Threshold   : LST > {THRESHOLD_C} °C")
print(f"  Sectors     : {SECTORS_GPKG.name}")
print(f"  LST raster  : {Path(RASTER_FILES[TARGET]).name}")
print(f"  Output      : {OD}")


# =============================================================================
#%% 2) LOAD AND PROJECT ONTO THE LST GRID
# =============================================================================

print("\nLoading sectors and LST raster ...")

sec = gpd.read_file(SECTORS_GPKG)
if "CD_SETOR" not in sec.columns:
    raise KeyError(f"CD_SETOR not found in {SECTORS_GPKG.name}")

with rasterio.open(RASTER_FILES[TARGET]) as src:
    lst      = src.read(1).astype("float32")
    lst_crs  = src.crs
    lst_tf   = src.transform
    lst_shape = src.shape

print(f"  Sectors     : {len(sec):,}  ({sec.crs.to_string()})")
print(f"  LST raster  : {lst_shape[1]} x {lst_shape[0]} px "
      f"@ {abs(lst_tf.a):.0f} m  ({lst_crs})")

sec_m = sec.to_crs(lst_crs)


# =============================================================================
#%% 3) PARAMETER 1 — UHI PIXELS (any pixel above the threshold)
# =============================================================================

print("\nRasterising sector ids and scanning the LST raster ...")

sector_id = rasterize(
    ((geom, i + 1) for i, geom in enumerate(sec_m.geometry)),
    out_shape=lst_shape, transform=lst_tf, fill=0, dtype="int32",
)

# One pass over the raster: keep only valid pixels inside a sector, then take
# the per-sector maximum.
flat_id  = sector_id.ravel()
flat_lst = lst.ravel()
valid    = (flat_id > 0) & np.isfinite(flat_lst)

n_px_valid = int(valid.sum())
n_sec      = len(sec_m)
sector_max = np.full(n_sec + 1, -np.inf, dtype="float64")
np.maximum.at(sector_max, flat_id[valid], flat_lst[valid])

# np.maximum.at on int keys is exact here (no float accumulation).
sector_max = sector_max[1:]
has_px     = np.isfinite(sector_max)

uhi_pixels = (has_px & (sector_max > THRESHOLD_C)).astype("int8")

print(f"  Valid pixels in sectors : {n_px_valid:,}")
print(f"  Sectors with any pixel  : {int(has_px.sum()):,} / {n_sec:,}")
print(f"  UHI_pixels == 1         : {int(uhi_pixels.sum()):,} "
      f"({uhi_pixels.mean()*100:.1f}%)")


# =============================================================================
#%% 4) PARAMETERS 2-3 AND PRIORITY CLASS
# =============================================================================

demo = sec_m["vuln_demo_50"].to_numpy().astype(bool)
econ = sec_m["vuln_econ_50"].to_numpy().astype(bool)
uhi  = uhi_pixels.astype(bool)

priority = np.full(n_sec, "None", dtype=object)

low  = (uhi & ~demo & ~econ) | (~uhi & demo & econ)
med  = uhi & (demo ^ econ)
high = uhi & demo & econ

priority[low]  = "Low"
priority[med]  = "Medium"
priority[high] = "High"

n_flag = uhi.astype(int) + demo.astype(int) + econ.astype(int)
print("\n  Parameter totals:")
print(f"    P1 UHI_pixels   = 1 : {int(uhi.sum()):>7,}")
print(f"    P2 vuln_demo_50 = 1 : {int(demo.sum()):>7,}")
print(f"    P3 vuln_econ_50 = 1 : {int(econ.sum()):>7,}")
print(f"\n  Parameter sum distribution: "
      f"{pd.Series(n_flag).value_counts().sort_index().to_dict()}")

print("\n  Priority classes:")
for name, _ in PRIORITY:
    k = int((priority == name).sum())
    print(f"    {name:<7s} {k:>7,}  ({k/n_sec*100:5.1f}%)")

# Cross-check the rules against the flags, so a logic slip cannot pass silently
chk = pd.crosstab(pd.Series(n_flag, name="n_flags"),
                  pd.Series(priority, name="priority"))
print("\n  n_flags x priority:")
print(chk.to_string())


# =============================================================================
#%% 5) EXPORT TABLE
# =============================================================================

out = sec_m.copy()
out["UHI_pixels"]    = uhi_pixels
out["vuln_demo_50"]  = demo
out["vuln_econ_50"]  = econ
out["LST_max"]       = np.where(has_px, sector_max, np.nan)
out["priority"]      = priority

pq_path  = OD / "sectors_prioritization.parquet"
csv_path = OD / "sectors_prioritization.csv"
out.to_parquet(pq_path, index=False)
out.drop(columns="geometry").to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"\n  {pq_path.name}  ({pq_path.stat().st_size/1024**2:.1f} MB)")
print(f"  {csv_path.name}")


# =============================================================================
#%% 6) MAP
# =============================================================================

print("\nPlotting ...")

disp = out
xmin, ymin, xmax, ymax = disp.total_bounds
map_ar = (ymax - ymin) / (xmax - xmin)

TOP, BOTTOM = 0.945, 0.010
FIG_H = FIG_W * map_ar / (TOP - BOTTOM)

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax  = fig.add_axes([0.0, BOTTOM, 1.0, TOP - BOTTOM])

for name, colour in reversed(PRIORITY):      # lowest class first
    sel = disp[disp["priority"] == name]
    if len(sel):
        sel.plot(ax=ax, color=colour, edgecolor="none", zorder=3)

bnd = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if bnd.crs != disp.crs:
    bnd = bnd.to_crs(disp.crs)

zoning = gpd.read_file(ZONING_PATH)
if zoning.crs != disp.crs:
    zoning = zoning.to_crs(disp.crs)
urban = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]
if urban.empty:
    raise RuntimeError(
        f"No '{URBAN_VALUE}' features in {ZONING_PATH.name} — check {URBAN_FIELD}."
    )

# Rural area = municipality minus the urban perimeter
rural = gpd.GeoSeries([bnd.union_all().difference(urban.union_all())],
                      crs=disp.crs)
rural.plot(ax=ax, facecolor="none", edgecolor=RURAL_COLOR,
           hatch=RURAL_HATCH, linewidth=0.0, zorder=4)

bnd.boundary.plot(ax=ax, edgecolor="black", linewidth=0.4, zorder=5)
urban.boundary.plot(ax=ax, color="black", linewidth=1.0,
                    linestyle="solid", zorder=6)

ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_title(f"Sector prioritisation — LST > {THRESHOLD_C:g} °C and social "
             f"vulnerability", fontsize=9, fontweight="bold", loc="left")

# ── legend card, bottom-right ───────────────────────────────────────────────
LEG_FRAC_W     = 0.40
LEG_X0, LEG_X1 = 0.0, 10.0
LEG_Y0, LEG_Y1 = 0.0, 8.6
LEG_W,  LEG_H  = LEG_X1 - LEG_X0, LEG_Y1 - LEG_Y0
leg_h_in       = LEG_FRAC_W * FIG_W * (LEG_H / LEG_W)

axL = fig.add_axes([1.0 - 0.012 - LEG_FRAC_W, 0.012 + 0.10,
                    LEG_FRAC_W, leg_h_in / FIG_H])
axL.set_xlim(LEG_X0, LEG_X1)
axL.set_ylim(LEG_Y0, LEG_Y1)
axL.set_aspect("equal", adjustable="box")
axL.set_facecolor("white")
axL.set_xticks([]); axL.set_yticks([])
for sp in axL.spines.values():
    sp.set_visible(False)

axL.text(0.2, 8.05, "Priority classes", ha="left", va="top",
         fontsize=8, fontweight="bold")

SW_W, SW_H = 1.15, 0.95
for k, (name, colour) in enumerate(PRIORITY):
    y  = 6.55 - k * 1.45
    n  = int((priority == name).sum())
    axL.add_patch(Rectangle((0.3, y), SW_W, SW_H, facecolor=colour,
                            edgecolor="0.55" if name == "None" else "none",
                            linewidth=0.5))
    axL.text(1.70, y + SW_H * 0.66, name, ha="left", va="center",
             fontsize=7, fontweight="bold", color="0.10")
    axL.text(1.70, y + SW_H * 0.26, f"{n:,} sectors ({n/n_sec*100:.1f}%)",
             ha="left", va="center", fontsize=6, color="0.25")

axL.text(0.3, 1.95, "UHI pixel: LST > " + f"{THRESHOLD_C:g} °C (any pixel)",
         ha="left", va="center", fontsize=5.9, color="0.25")
axL.text(0.3, 1.60, "Social: vuln_demo_50 / vuln_econ_50 = True",
         ha="left", va="center", fontsize=5.9, color="0.25")

# Urban / rural key — square symbols, matching the map (urban = plain area
# inside the black outline, rural = hatched)
axL.add_patch(Rectangle((0.3, 0.92), 0.55, 0.55, facecolor="white",
                        edgecolor="black", linewidth=0.6))
axL.text(1.05, 1.19, "Urban area (PDE 2014)", ha="left", va="center",
         fontsize=5.9, color="0.15")

axL.add_patch(Rectangle((0.3, 0.24), 0.55, 0.55, facecolor="white",
                        edgecolor=RURAL_COLOR, hatch=RURAL_HATCH, linewidth=0))
axL.text(1.05, 0.51, "Rural area (hatched)", ha="left", va="center",
         fontsize=5.9, color="0.15")

fig.suptitle("São Paulo — priority sectors combining surface heat and "
             "social vulnerability", fontsize=9, fontweight="bold", y=1.035)

out_png = OD / "mapa_priorizacao_uhi_vuln.png"
fig.savefig(out_png, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"  {out_png.name}  ({out_png.stat().st_size/1024**2:.1f} MB)")
print(f"  {out_png}")


# =============================================================================
#%% SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("SUMMARY — 12 (prioritisation)")
print("=" * 65)
print(f"  Threshold        : LST > {THRESHOLD_C:g} °C")
print(f"  Sectors          : {n_sec:,}")
print(f"  Sectors scanned  : {int(has_px.sum()):,}  (no pixel: {int((~has_px).sum()):,})")

for name, _ in PRIORITY:
    k = int((priority == name).sum())
    sub = disp[disp["priority"] == name]
    lst_med = float(np.nanmedian(sub["LST_max"])) if len(sub) else float("nan")
    print(f"  {name:<7s} {k:>7,}  ({k/n_sec*100:5.1f}%)  "
          f"median sector LST max {lst_med:5.2f} °C")

hi = disp[disp["priority"] == "High"]
if len(hi):
    print(f"\n  High priority: {len(hi):,} sectors, "
          f"population {int(hi['v0001'].sum()):,} "
          f"(median sector LST max {np.nanmedian(hi['LST_max']):.1f} °C)")

print(f"\n  Exported to      : {OD}")
print("=" * 65 + "\n")


# =============================================================================
#%% 7) EXPORT — SECTORS AND POPULATION PER PRIORITY CLASS
# =============================================================================

print("\n" + "=" * 65)
print("EXPORT — SECTORS AND POPULATION PER PRIORITY CLASS")
print("=" * 65)

POP_FIELD = "v0001"        # IBGE 2022 total residents per census sector
if POP_FIELD not in disp.columns:
    raise KeyError(
        f"\n  Population column '{POP_FIELD}' not found in {SECTORS_GPKG.name}.\n"
        f"  Available columns: {list(disp.columns)}"
    )

print(f"\n  Population field : {POP_FIELD}")
print(f"  Heat rule        : LST > {THRESHOLD_C:g} °C on any pixel of the sector")

pop  = pd.to_numeric(disp[POP_FIELD], errors="coerce").fillna(0.0)
prio = pd.Series(priority, index=disp.index)

# Rule text mirrors the class definitions in the module docstring.
RULE_TEXT = {
    "High":   "heat + vuln_demo_50 + vuln_econ_50",
    "Medium": "heat + exactly one of vuln_demo_50 / vuln_econ_50",
    "Low":    "heat without social vulnerability, or both flags without heat",
    "None":   "no heat and at most one flag",
}

pop_total = float(pop.sum())

rows = []
for name, _ in PRIORITY:
    mask = (prio == name).to_numpy()
    n_g  = int(mask.sum())
    p_g  = float(pop[mask].sum())
    rows.append({
        "priority":       name,
        "rule":           RULE_TEXT[name],
        "n_sectors":      n_g,
        "pct_sectors":    round(100 * n_g / n_sec, 2),
        "population":     int(round(p_g)),
        "pct_population": (round(100 * p_g / pop_total, 2)
                           if pop_total else np.nan),
    })


if sum(r["n_sectors"] for r in rows) != n_sec:
    raise AssertionError("Priority classes do not partition the sectors")

rows.append({
    "priority":       "Total",
    "rule":           "",
    "n_sectors":      n_sec,
    "pct_sectors":    100.0,
    "population":     int(round(pop_total)),
    "pct_population": 100.0 if pop_total else np.nan,
})

df_prio = pd.DataFrame(rows)
csv_path = OD / "priority_sectors_population.csv"
df_prio.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\n  Sectors and population per priority class:")
print(df_prio.to_string(index=False))
print(f"\n  Saved: {csv_path.name}  ({csv_path.stat().st_size/1024:.1f} KB)")
print("=" * 65 + "\n")
