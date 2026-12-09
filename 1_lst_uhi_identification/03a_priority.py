# -*- coding: utf-8 -*-
"""
03a_priority.py — UHI São Paulo
===================================
Counts, for every census sector, how many 30 m LST pixels exceed a fixed
surface-temperature threshold. This is the "heat exposure" weight used by the
sector prioritisation stage: a sector with more hot pixels carries more SUHI
area, regardless of where inside it those pixels sit.

Definitions
  SUHI_pixels = number of LST pixels whose centre falls inside the sector and
                whose LST > THRESHOLD_C. Nodata pixels are ignored.

  priority    = four classes combining heat exposure (SUHI_pixels > 0) with the
                two social vulnerability flags:
                  High    heat + vuln_demo_50 + vuln_econ_50
                  Medium  heat + exactly one of the two flags
                  Low     heat with no social vulnerability,
                          OR both flags but no hot pixel
                  None    no heat and at most one flag

Pixel assignment follows the raster convention used elsewhere in the pipeline
(10, 12, 14): each pixel belongs to the sector that contains its centre
(all_touched=False), so the per-sector counts sum to the city-wide count.

Input
  data/SP_sectors_vulnerability.parquet        (census sectors, EPSG:4674)
  data/00_SaoPaulo_Median_ST_Summers_2022-2026.tif   (LST, °C, 30 m)
  data/SaoPaulo_City_Boundary_UTM23S.shp             (municipal outline)

Output → outputs/1_lst_uhi_identification/
  sectors_SUHI_pixels.parquet
  sectors_SUHI_pixels.csv
  sectors_SUHI_pixels.gpkg   (layer: sectors_priority)
  mapa_prioridade_SUHI.png

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import (
    RASTER_FILES, SECTORS_PATH, BOUNDARY_PATH, OUTPUT_DIR, TARGET,
)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 65)
print("03a — SUHI PIXELS PER CENSUS SECTOR — UHI São Paulo")
print("=" * 65)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

THRESHOLD_C = 41.9                    # LST (°C) above which a pixel counts as SUHI
OUT_FIELD   = "SUHI_pixels"
PRIORITY_FIELD = "priority"


PRIORITY = [
    ("High",   "#c0392b"),   # red
    ("Medium", "#e67e22"),   # orange
    ("Low",    "#f1c40f"),   # yellow
    ("None",   "#dcdcdc"),   # grey
]
PRIORITY_COLOR = dict(PRIORITY)

DPI   = 300

OUT_DIR = OUTPUT_DIR / "1_lst_uhi_identification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (SECTORS_PATH, RASTER_FILES[TARGET], BOUNDARY_PATH):
    if not Path(p).exists():
        raise FileNotFoundError(f"\n  File not found: {p}")

print(f"\n  Threshold   : LST > {THRESHOLD_C} °C")
print(f"  Sectors     : {SECTORS_PATH.name}")
print(f"  LST raster  : {Path(RASTER_FILES[TARGET]).name}")
print(f"  Output      : {OUT_DIR}")


# =============================================================================
#%% 2) LOAD SECTORS AND LST RASTER
# =============================================================================

print("\nLoading census sectors ...")
t0 = time.time()

sec = gpd.read_parquet(SECTORS_PATH)
print(f"  Sectors     : {len(sec):,}  ({time.time()-t0:.1f}s)")
print(f"  CRS origem  : {sec.crs.to_string()}")

if "CD_SETOR" not in sec.columns:
    raise KeyError(f"CD_SETOR not found in {SECTORS_PATH.name}")

print("\nLoading LST raster ...")
with rasterio.open(RASTER_FILES[TARGET]) as src:
    lst       = src.read(1).astype("float32")
    lst_crs   = src.crs
    lst_tf    = src.transform
    lst_shape = src.shape

print(f"  Grid        : {lst_shape[1]} × {lst_shape[0]} px @ {abs(lst_tf.a):.0f} m")
print(f"  CRS         : {lst_crs}")

# Finiteness as the validity test.
lst_valid = np.isfinite(lst)
n_valid   = int(lst_valid.sum())
print(f"  Valid pixels: {n_valid:,}  (min {lst[lst_valid].min():.2f} °C, "
      f"max {lst[lst_valid].max():.2f} °C)")

n_hot_total = int((lst_valid & (lst > THRESHOLD_C)).sum())
print(f"  Pixels > {THRESHOLD_C} °C: {n_hot_total:,} "
      f"({100.0 * n_hot_total / n_valid:.2f}% of valid)")

if sec.crs != lst_crs:
    print(f"\nReprojecting sectors → {lst_crs} ...")
    sec = sec.to_crs(lst_crs)


# =============================================================================
#%% 3) RASTERISE SECTOR IDS AND COUNT HOT PIXELS PER SECTOR
# =============================================================================

print("\nRasterising sector ids ...")
t0 = time.time()

n_sec = len(sec)
sector_ids = rasterize(
    ((geom, i + 1) for i, geom in enumerate(sec.geometry)),
    out_shape=lst_shape, transform=lst_tf,
    fill=0, dtype="int32", all_touched=False,
)
print(f"  Done in {time.time()-t0:.1f}s")

# Single pass: keep only valid pixels inside a sector, then count them per id.
inside = sector_ids > 0
hot    = inside & lst_valid & (lst > THRESHOLD_C)

counts = np.bincount(sector_ids[hot].astype(np.int64),
                     minlength=n_sec + 1)[1:]
n_px_sector = np.bincount(sector_ids[inside].astype(np.int64),
                          minlength=n_sec + 1)[1:]

del lst, lst_valid, inside, hot
sec[OUT_FIELD] = counts.astype("int64")

n_hot_assigned = int(counts.sum())
print(f"\n  Sectors                     : {n_sec:,}")
print(f"  Pixels inside a sector      : {int(n_px_sector.sum()):,}")
print(f"  Hot pixels assigned         : {n_hot_assigned:,} / {n_hot_total:,}")
if n_hot_assigned != n_hot_total:
    print(f"  Note: {n_hot_total - n_hot_assigned:,} hot pixels lie outside "
          "every sector and are not attributed.")
print(f"  Sectors with SUHI_pixels > 0: {int((counts > 0).sum()):,} "
      f"({100.0 * (counts > 0).mean():.1f}%)")

print(f"\n  {OUT_FIELD} distribution:")
desc = pd.Series(counts).describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99])
print(desc.to_string())


# =============================================================================
#%% 4) PRIORITY CLASS — HEAT EXPOSURE x SOCIAL VULNERABILITY
# =============================================================================

print("\nClassifying sectors ...")

demo = sec["vuln_demo_50"].to_numpy(dtype=bool)
econ = sec["vuln_econ_50"].to_numpy(dtype=bool)
heat = sec[OUT_FIELD].to_numpy() > 0

priority = np.full(n_sec, "None", dtype=object)

low  = (heat & ~demo & ~econ) | (~heat & demo & econ)
med  = heat & (demo ^ econ)
high = heat & demo & econ

priority[low]  = "Low"
priority[med]  = "Medium"
priority[high] = "High"

sec[PRIORITY_FIELD] = priority

print("\n  Priority classes:")
for name, _ in PRIORITY:
    k = int((priority == name).sum())
    print(f"    {name:<7s} {k:>7,}  ({k/n_sec*100:5.1f}%)")

# Cross-check the rules against the flags: each of the eight combinations must
# land in exactly one class, so a logic slip cannot pass silently.
chk = pd.crosstab(
    [pd.Series(heat, name="SUHI>0"),
     pd.Series(demo, name="vuln_demo_50"),
     pd.Series(econ, name="vuln_econ_50")],
    pd.Series(priority, name=PRIORITY_FIELD),
)
print("\n  Flags x priority:")
print(chk.to_string())


# =============================================================================
#%% 5) SAVE
# =============================================================================

pq_path  = OUT_DIR / "sectors_SUHI_pixels.parquet"
csv_path = OUT_DIR / "sectors_SUHI_pixels.csv"
gpkg_path = OUT_DIR / "sectors_SUHI_pixels.gpkg"
GPKG_LAYER = "sectors_priority"

sec.to_parquet(pq_path, index=False)
sec.drop(columns="geometry").to_csv(csv_path, index=False, encoding="utf-8-sig")
sec.to_file(gpkg_path, driver="GPKG", layer=GPKG_LAYER)

print(f"\n  Saved: {pq_path.name}  ({pq_path.stat().st_size/1024**2:.1f} MB)")
print(f"  Saved: {csv_path.name}  ({csv_path.stat().st_size/1024**2:.1f} MB)")
print(f"  Saved: {gpkg_path.name}  ({gpkg_path.stat().st_size/1024**2:.1f} MB)"
      f"  [layer: {GPKG_LAYER}]")

top = sec.nlargest(10, OUT_FIELD)[["CD_SETOR", OUT_FIELD, PRIORITY_FIELD]]
print(f"\n  Top 10 sectors by {OUT_FIELD}:")
print(top.to_string(index=False))


# =============================================================================
#%% 6) MAP — PRIORITY CLASSES INSIDE THE MUNICIPAL OUTLINE
# =============================================================================

print("\nPlotting priority map ...")
t0 = time.time()

MAP_W_IN  = 7.4                       # width of the map panel (inches)
LEG_W_IN  = 2.0                       # legend panel (inches)
FIG_W_TOT = MAP_W_IN + LEG_W_IN

xmin, ymin, xmax, ymax = sec.total_bounds
map_ar = (ymax - ymin) / (xmax - xmin)

TOP, BOTTOM = 0.950, 0.005
FIG_H = MAP_W_IN * map_ar / (TOP - BOTTOM)

fig = plt.figure(figsize=(FIG_W_TOT, FIG_H))
ax  = fig.add_axes([0.0, BOTTOM, MAP_W_IN / FIG_W_TOT, TOP - BOTTOM])

# Lowest class first so a sector is never overpainted by a less urgent one.
for name, colour in reversed(PRIORITY):
    sel = sec[sec[PRIORITY_FIELD] == name]
    if len(sel):
        sel.plot(ax=ax, color=colour, edgecolor="none", zorder=3)

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != sec.crs:
    boundary = boundary.to_crs(sec.crs)
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.7, zorder=5)

ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.set_title(f"Sector priority — SUHI (LST > {THRESHOLD_C:g} °C) × social "
             "vulnerability", fontsize=9, fontweight="bold", loc="left", pad=8)
ax.text(0.0, 1.004, f"São Paulo — {n_sec:,} census sectors",
        transform=ax.transAxes, fontsize=6.5, color="0.30",
        ha="left", va="bottom")

handles = [
    Patch(facecolor=PRIORITY_COLOR[name],
          edgecolor="0.55" if name == "None" else "none", linewidth=0.5,
          label=f"{name}  ({int((priority == name).sum()):,} — "
                f"{(priority == name).mean()*100:.1f}%)")
    for name, _ in PRIORITY
]
fig.legend(handles=handles, loc="upper left",
           bbox_to_anchor=((MAP_W_IN + 0.15) / FIG_W_TOT, TOP - 0.02),
           frameon=False, fontsize=7.5, title="Priority",
           title_fontsize=8.5, alignment="left",
           handlelength=1.5, labelspacing=0.8, borderpad=0.0)

# Rule reminder under the legend, so the figure is self-explanatory
fig.text((MAP_W_IN + 0.15) / FIG_W_TOT, 0.40,
         "High\n   heat + both vulnerability flags\n\n"
         "Medium\n   heat + one vulnerability flag\n\n"
         "Low\n   heat without social vulnerability,\n"
         "   or both flags without heat\n\n"
         "None\n   no heat, at most one flag\n\n"
         f"Heat = any LST pixel > {THRESHOLD_C:g} °C\n"
         "in the sector (30 m grid)",
         fontsize=6.2, color="0.30", ha="left", va="top", linespacing=1.5)

png_path = OUT_DIR / "priority_map_SUHI.png"
fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"  Saved: {png_path.name}  ({time.time()-t0:.1f}s)")

print("\n" + "=" * 65 + "\n")
