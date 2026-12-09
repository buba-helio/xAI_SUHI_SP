# -*- coding: utf-8 -*-
"""
13a_main_driver_priority.py — Main heat driver, one panel per driver
===================================================================
Four panels in one row (legend below, horizontal), one panel per driver:

  1  BuiltUpSurface    3  TreeCanopyCover
  2  BuildUpHeight     4  Albedo

Each panel draws only its own driver, so the comparison is driver-to-driver.
Every panel uses the same encoding: sectors are filled polygons with no
outline, and colour = priority class

Input
  outputs/4_risk/13_dominant_driver/sectors_dominant_driver_urban_AllPredictors.parquet
  data/SaoPaulo_City_Boundary_UTM23S.shp
  data/geoportal_pde2014_v_zu_zr_01a_map_v2.geojson

Output → outputs/4_risk/13a_mainDriverPriority/
  main_driver_priority_map.png
  selected_sectors.csv

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gc

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from config import OUTPUT_DIR, BOUNDARY_PATH, ZONING_PATH, RASTER_FILES, TARGET, MODEL_NAME

# Windows consoles often default to a legacy code page that cannot encode the
# °C / → glyphs printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 68)
print("13a — MAIN HEAT DRIVER BY PRIORITY CLASS")
print("=" * 68)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

UHI_THRESHOLD = 41.9        # °C, same threshold as script 12
RING_RADIUS_M = 2000.0      # ring radius on the map (metres, UTM 23S)

# Minimum sector area for the highlighted sector
MIN_SECTOR_AREA_M2  = 10_000.0
MIN_SECTOR_AREA_KM2 = MIN_SECTOR_AREA_M2 / 1e6

PANELS = [
    ("Urban morphology", ["BuiltUpSurface", "BuildUpHeight"]),
    ("Vegetation",       ["TreeCanopyCover"]),
    ("Albedo",           ["Albedo"]),
]
# One panel per driver, in the same family order as the terminal report
DRIVER_SEQUENCE = [d for _, ds in PANELS for d in ds]

# Driver names for the panel titles (colour no longer encodes the driver)
DRIVER_EN = {
    "BuiltUpSurface":  "Built-up surface",
    "BuildUpHeight":   "Building height",
    "TreeCanopyCover": "Tree canopy cover",
    "NonTreeVegCover": "Non-tree vegetation",
    "Albedo":          "Albedo",
}

PRIORITY_COLORS = {
    "Low":    "#EAC11A",
    "Medium": "#E0802B",
    "High":   "#BD4134",
}
PRIORITY_ORDER = ["Low", "Medium", "High"]      
BG_COLOR = "#DCDCDC"                            

PQ_PATH = (OUTPUT_DIR / "4_risk" / "13_dominant_driver"
           / f"sectors_dominant_driver_urban_{MODEL_NAME}.parquet")
OD = OUTPUT_DIR / "4_risk" / "13a_mainDriverPriority"
OD.mkdir(parents=True, exist_ok=True)

for p in (PQ_PATH, BOUNDARY_PATH, ZONING_PATH):
    if not Path(p).exists():
        raise FileNotFoundError(
            f"\n  File not found: {p}\n"
            "  Run script 13_dominant_driver.py first."
        )

print(f"\n  Model     : {MODEL_NAME}")
print(f"  UHI pixel : LST > {UHI_THRESHOLD:g} °C (reported, not used to rank)")
print(f"  Rings     : High-priority sector with the largest mean SHAP of its "
      f"driver, area ≥ {MIN_SECTOR_AREA_M2:,.0f} m²")
print(f"  Output    : {OD}")


# =============================================================================
#%% 2) SECTORS, BOUNDARY AND URBAN PERIMETER
# =============================================================================

print("\nLoading sectors, boundary and urban perimeter ...")

sec = gpd.read_parquet(PQ_PATH)

bnd = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
zoning = gpd.read_file(ZONING_PATH)
if bnd.crs != sec.crs:
    bnd = bnd.to_crs(sec.crs)
if zoning.crs != sec.crs:
    zoning = zoning.to_crs(sec.crs)
urban = zoning[zoning["nm_perimetro_divisao_pde"] == "Zona Urbana"]

print(f"  Sectors   : {len(sec):,}  ({sec.crs.to_string()})")
print("  Priority  : " + " | ".join(
    f"{p} {int((sec['priority'] == p).sum()):,}" for p in PRIORITY_ORDER))


# =============================================================================
#%% 2b) ACTUAL PIXEL COUNT > 41.9 °C PER SECTOR
# =============================================================================

print("\nCounting pixels above the UHI threshold per sector ...")

with rasterio.open(RASTER_FILES[TARGET]) as src:
    lst      = src.read(1).astype("float32")
    lst_tf   = src.transform
    lst_crs  = src.crs
    lst_shape = src.shape

if sec.crs != lst_crs:
    raise RuntimeError(f"Sector CRS {sec.crs} differs from LST CRS {lst_crs}")

sector_id = rasterize(
    ((geom, i + 1) for i, geom in enumerate(sec.geometry)),
    out_shape=lst_shape, transform=lst_tf, fill=0, dtype="int32",
    all_touched=False,
)

flat_id  = sector_id.ravel()
flat_lst = lst.ravel()
valid    = (flat_id > 0) & np.isfinite(flat_lst)
hot      = valid & (flat_lst > UHI_THRESHOLD)

sec["n_uhi_px"]   = np.bincount(flat_id[hot], minlength=len(sec) + 1)[1:]
sec["n_valid_px"] = np.bincount(flat_id[valid], minlength=len(sec) + 1)[1:]

print(f"  Valid pixels in sectors : {int(valid.sum()):,}")
print(f"  Pixels > {UHI_THRESHOLD:g} °C      : {int(hot.sum()):,}")
print(f"  Max per sector          : {int(sec['n_uhi_px'].max()):,}")

del lst, sector_id, flat_id, flat_lst, valid, hot
gc.collect()


# =============================================================================
#%% 3) SELECTION — ONE SECTOR PER DRIVER (High, most pixels > 41.9 °C)
# =============================================================================

selected = {}
for _, drivers in PANELS:
    for drv in drivers:
        cand = sec[(sec["driver"] == drv)
                   & (sec["priority"] == "High")
                   & (sec["area_km2"] >= MIN_SECTOR_AREA_KM2)]
        if len(cand) and cand["dominant_mean_shap"].max() > 0:
            selected[drv] = cand.loc[cand["dominant_mean_shap"].idxmax()]


# =============================================================================
#%% 4) FIGURE — 4 PANELS IN ONE ROW + HORIZONTAL LEGEND
# =============================================================================

print("\nPlotting ...")

bx0, by0, bx1, by1 = bnd.total_bounds          
span = max(bx1 - bx0, by1 - by0)
PAD  = 0.03 * span
xlim = (bx0 - PAD, bx1 + PAD)
ylim = (by0 - PAD, by1 + PAD)


FIG_W      = 17.4
LEG_BAND   = 0.10          
TARGET_TOP = 0.80       
GAP_X      = 0.004
n_panels   = len(DRIVER_SEQUENCE)

ar     = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])       
w_frac = (1 - (n_panels + 1) * GAP_X) / n_panels
h_frac = TARGET_TOP - LEG_BAND
fig_h  = w_frac * FIG_W * ar / h_frac

fig  = plt.figure(figsize=(FIG_W, fig_h))
axes = [fig.add_axes([GAP_X + i * (w_frac + GAP_X), LEG_BAND, w_frac, h_frac])
        for i in range(n_panels)]


def plot_ring(ax, geom, label):
    """2 km ring + sector code, label kept inside the panel."""
    pt = geom.representative_point()
    for lw, colour, z in ((3.4, "white", 9), (1.5, "black", 10)):
        ax.add_patch(Circle((pt.x, pt.y), RING_RADIUS_M, facecolor="none",
                            edgecolor=colour, linewidth=lw, zorder=z))

    x0, x1 = xlim
    y0, y1 = ylim
    tx = min(max(pt.x, x0 + 0.16 * (x1 - x0)), x1 - 0.16 * (x1 - x0))
    ty = min(pt.y + RING_RADIUS_M * 1.15, y1 - 0.03 * (y1 - y0))
    ax.annotate(label, xy=(pt.x, pt.y), xytext=(tx, ty),
                ha="center", va="bottom", fontsize=6.0, color="black",
                zorder=11,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="0.45", linewidth=0.5, alpha=0.95))


for ax, drv in zip(axes, DRIVER_SEQUENCE):
    n_drv   = int((sec["driver"] == drv).sum())
    drv_sec = sec[sec["driver"] == drv]


    bnd.plot(ax=ax, facecolor=BG_COLOR, edgecolor="none", zorder=1)


    for pr in PRIORITY_ORDER:
        sub = drv_sec[drv_sec["priority"] == pr]
        if sub.empty:
            continue
        sub.plot(ax=ax, facecolor=PRIORITY_COLORS[pr], edgecolor="none",
                 zorder=3 + PRIORITY_ORDER.index(pr))

    # selected sector: ring + label (black edge only on the highlighted one)
    row = selected.get(drv)
    if row is not None:
        gpd.GeoSeries([row.geometry], crs=sec.crs).plot(
            ax=ax, facecolor="none", edgecolor="black", linewidth=0.9, zorder=8)
        plot_ring(ax, row.geometry,
                  f"{row['CD_SETOR']}\n"
                  f"{row['dominant_mean_shap']:+.2f} °C mean SHAP")
    else:
        ax.text(0.02, 0.02, "no High-priority sector", transform=ax.transAxes,
                fontsize=7.5, color="0.25", va="bottom")

    bnd.boundary.plot(ax=ax, edgecolor="0.25", linewidth=0.7, zorder=6)
    urban.boundary.plot(ax=ax, edgecolor="0.4", linewidth=0.7,
                        linestyle="--", zorder=6)

    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(f"{DRIVER_EN[drv]}  —  {n_drv:,} sectors",
                 fontsize=10.5, fontweight="bold", pad=5)

handles = [Patch(facecolor=PRIORITY_COLORS[p], edgecolor="none",
                 label=f"{p} priority") for p in PRIORITY_ORDER]
handles.append(Patch(facecolor=BG_COLOR, edgecolor="none",
                     label="City base — no sector of this driver"))
handles.append(Line2D([], [], marker="o", markersize=9, linestyle="none",
                      markerfacecolor="none", markeredgecolor="black",
                      markeredgewidth=1.3,
                      label="High-priority sector with the largest "
                            "contribution of that driver"))

fig.legend(handles=handles, loc="lower center",
           bbox_to_anchor=(0.5, 0.005), ncol=len(handles),
           frameon=False, fontsize=9, handlelength=1.8,
           columnspacing=2.2, handletextpad=0.7)

fig.suptitle("Dominant modifiable heat driver by priority class",
             fontsize=13.5, fontweight="bold", y=TARGET_TOP + 0.05)

png = OD / "main_driver_priority_map.png"
fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print(f"  {png.name}")


# =============================================================================
#%% 5) SELECTED SECTORS
# =============================================================================

print("\n" + "=" * 68)
print("SELECTED SECTORS — High priority, largest mean SHAP of the driver, "
      f"area ≥ {MIN_SECTOR_AREA_M2:,.0f} m²")
print("=" * 68)

rows = []
for title, drivers in PANELS:
    print(f"\n  {title}")
    for drv in drivers:
        row = selected.get(drv)
        if row is None:
            print(f"    {drv:<18s}: no High-priority sector above the floor "
                  "— no ring")
            continue
        print(f"    {drv:<18s}: {row['CD_SETOR']}  "
              f"mean SHAP {row['dominant_mean_shap']:+.2f} °C | "
              f"area {row['area_km2'] * 1e6:>8,.0f} m² | "
              f"valid px {int(row['n_valid_px']):>5,} | "
              f"> {UHI_THRESHOLD:g} °C {int(row['n_uhi_px']):>5,} px | "
              f"LST max {row['lst_max']:.1f} °C | "
              f"pop {row['pop']:,.0f}")
        rows.append({
            "panel": title, "driver": drv, "CD_SETOR": row["CD_SETOR"],
            "priority": row["priority"],
            "driver_mean_shap": row["dominant_mean_shap"],
            "area_m2": row["area_km2"] * 1e6,
            "n_uhi_px": int(row["n_uhi_px"]),
            "n_valid_px": int(row["n_valid_px"]),
            "n_px_urban": int(row["n_px"]),
            "lst_max": row["lst_max"],
            "lst_mean": row["lst_mean"],
            "pop": row["pop"],
            "area_km2": row["area_km2"],
        })

sel = pd.DataFrame(rows)
sel.to_csv(OD / "selected_sectors.csv", index=False, encoding="utf-8-sig")
print("\n  selected_sectors.csv")

print("\n  Sector IDs: " + ", ".join(str(r["CD_SETOR"]) for r in rows))
print("=" * 68 + "\n")
