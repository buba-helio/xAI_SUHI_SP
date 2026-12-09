# -*- coding: utf-8 -*-
"""
10b — Maps of the sector table: mean LST and dominant heating driver (variables)
=================================================================================
Same figure as 10_map_lst_driver.py, but panel (b) classifies each sector by
the dominant INDIVIDUAL variable instead of the physical domain:

  (a) lst_mean   — mean land surface temperature of each sector (°C),
                   continuous colormap clipped at the 2nd/98th percentile 
  (b) dom_drv    — the single feature with the largest share of argmax-SHAP
                   pixels in the sector, i.e. what heats it most. All eight
                   predictors compete, topography included:
                   Albedo, BuiltUpSurface, BuildUpHeight, TreeCanopyCover,
                   NonTreeVegCover, DEM, Slope, CosAspect.

Both panels overlay the municipal boundary (solid black) and the PDE 2014
urban perimeter (continuous white line with a dark halo). Sector polygons are
clipped to the urban perimeter, so anything outside the outline is not drawn.
Sectors without urban pixels carry no LST/SHAP value and are drawn in grey.

Input
  outputs/4_risk/sectors_LST_SHAP_AllPredictors.parquet
  data/geoportal_pde2014_v_zu_zr_01a_map_v2.geojson   (urban perimeter)
  data/SaoPaulo_City_Boundary_UTM23S.shp              (municipal boundary)

Output → outputs/4_risk/10b_sector_maps_variables/
  mapa_LST_driver_variaveis_AllPredictors.png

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
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.patheffects as pe

from config import BOUNDARY_PATH, ZONING_PATH, OUTPUT_DIR, MODEL_NAME

# Windows consoles often default to a legacy code page that cannot encode the
# °C / glyphs printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 65)
print("10b — MAPS: MEAN LST AND DOMINANT VARIABLE BY CENSUS SECTOR")
print("=" * 65)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

DRIVER_COL   = "dom_drv"     # dominant single variable (all eight predictors)
URBAN_FIELD  = "nm_perimetro_divisao_pde"
URBAN_VALUE  = "Zona Urbana"
PCT_LO       = 2             # LST colour limits
PCT_HI       = 98
CMAP_LST     = "inferno"
CITY_BG      = "lightgrey"   # municipality as a background polygon
NODATA_COLOR = "0.90"
URBAN_COLOR  = "black"
URBAN_STYLE  = "-"
# Sector polygons are geometrically CLIPPED to the PDE 2014 urban perimeter:
# only the part lying inside the outline is drawn. Set False to map
# the full municipality.
CLIP_URBAN   = True
AXIS_PAD     = 0.01          # margin around the municipal extent
URBAN_HALO   = "0.1"
URBAN_PE     = [pe.Stroke(linewidth=0.5, foreground=URBAN_HALO), pe.Normal()]
FW           = 160 / 25.4    # 160 mm figure width

RISK_DIR = OUTPUT_DIR / "4_risk"
OD       = RISK_DIR / "10b_sector_maps_variables"
OD.mkdir(parents=True, exist_ok=True)

PQ_PATH = RISK_DIR / f"sectors_LST_SHAP_{MODEL_NAME}.parquet"
for p in (PQ_PATH, BOUNDARY_PATH, ZONING_PATH):
    if not Path(p).exists():
        raise FileNotFoundError(f"\n  File not found: {p}")

DRIVER_COLORS = {
    "TreeCanopyCover": "#1b5e20",
    "NonTreeVegCover": "#7cb342",
    "BuildUpHeight":   "#8d6e63",
    "BuiltUpSurface":  "#e64a19",
    "Albedo":          "#f9a825",
    "DEM":             "#1565c0",
    "Slope":           "#42a5f5",
    "CosAspect":       "#90caf9",
}
DRIVER_ORDER = ["TreeCanopyCover", "BuildUpHeight", "BuiltUpSurface",
                "Albedo", "NonTreeVegCover", "DEM", "Slope", "CosAspect"]


DRIVER_EN = {
    "TreeCanopyCover": "Tree canopy cover",
    "NonTreeVegCover": "Non-tree vegetation",
    "BuildUpHeight":   "Building height",
    "BuiltUpSurface":  "Built-up surface",
    "Albedo":          "Albedo",
    "DEM":             "Elevation (DEM)",
    "Slope":           "Slope",
    "CosAspect":       "Solar aspect",
}


# =============================================================================
#%% 2) LOAD SECTORS, BOUNDARY AND URBAN PERIMETER
# =============================================================================

print("\nLoading sectors, boundary and urban perimeter ...")

sec = gpd.read_parquet(PQ_PATH)
bnd = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if bnd.crs != sec.crs:
    bnd = bnd.to_crs(sec.crs)

zoning = gpd.read_file(ZONING_PATH)
if zoning.crs != sec.crs:
    zoning = zoning.to_crs(sec.crs)
urban = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]
if urban.empty:
    raise RuntimeError(
        f"No '{URBAN_VALUE}' features in {ZONING_PATH.name} — check {URBAN_FIELD}."
    )

print(f"  Sectors        : {len(sec):,}")
print(f"  Urban polygons : {len(urban):,}  ({urban.area.sum()/1e6:,.1f} km²)")
print(f"  CRS            : {sec.crs.to_string()}")

n_all = len(sec)
if CLIP_URBAN:
    # Boolean clip: intersection of every sector with the urban perimeter.
    urban_union = urban.union_all()
    clipped = shapely.intersection(sec.geometry.to_numpy(), urban_union)

    has_area = ~shapely.is_empty(clipped) & (shapely.area(clipped) > 0)
    print(f"  Clipped to urban: {int(has_area.sum()):,} / {n_all:,} sectors "
          f"retain area ({int(has_area.sum())/n_all*100:.1f}%)")

    sec = gpd.GeoDataFrame(
        sec.loc[has_area].drop(columns="geometry").reset_index(drop=True)
           .assign(geometry=clipped[has_area]),
        geometry="geometry", crs=sec.crs,
    )

# Frame both panels on the whole municipality, so the full outline of São Paulo
# is always visible regardless of the clipping above.
xmin, ymin, xmax, ymax = bnd.total_bounds
dx, dy = (xmax - xmin) * AXIS_PAD, (ymax - ymin) * AXIS_PAD
XLIM = (xmin - dx, xmax + dx)
YLIM = (ymin - dy, ymax + dy)

lst = sec["lst_mean"]
nodata = lst.isna()
vmin = float(lst.quantile(PCT_LO / 100))
vmax = float(lst.quantile(PCT_HI / 100))

print(f"  Mean LST       : {lst.mean():.2f} °C  "
      f"[{lst.min():.1f} – {lst.max():.1f}]  "
      f"| colour: p{PCT_LO}={vmin:.1f}  p{PCT_HI}={vmax:.1f}")
print(f"  No data        : {int(nodata.sum()):,} sectors (no urban pixels)")


# =============================================================================
#%% 3) FIGURE — 2 PANELS
# =============================================================================

print("\nPlotting ...")

TOP, BOTTOM = 0.90, 0.14
map_ar  = (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])     # height / width
FIG_H   = FW * 1.05
PANEL_H = (TOP - BOTTOM) * FIG_H
PANEL_W = PANEL_H / map_ar
FIG_W   = 2 * PANEL_W / 0.98

fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
fig.subplots_adjust(left=0.01, right=0.99, top=TOP, bottom=BOTTOM, wspace=0.02)

# ── (a) Mean LST per sector ─────────────────────────────────────────────────
ax1 = axes[0]
bnd.plot(ax=ax1, color=CITY_BG, edgecolor="none", zorder=0)
sec.plot(column="lst_mean", ax=ax1, cmap=CMAP_LST, vmin=vmin, vmax=vmax,
         linewidth=0, edgecolor="none", zorder=2,
         missing_kwds={"color": NODATA_COLOR})
urban.boundary.plot(ax=ax1, color=URBAN_COLOR, linewidth=1.1,
                    linestyle=URBAN_STYLE, path_effects=URBAN_PE, zorder=4)
bnd.boundary.plot(ax=ax1, edgecolor="black", linewidth=0.7, zorder=5)
ax1.set_aspect("equal")
ax1.axis("off")
ax1.set_xlim(*XLIM); ax1.set_ylim(*YLIM)
ax1.set_title(f"(a) Mean LST by census sector\n"
              f"n = {int((~nodata).sum()):,} sectors | "
              f"median {lst.median():.1f} °C",
              fontsize=8, fontweight="bold")

sm = plt.cm.ScalarMappable(cmap=CMAP_LST, norm=plt.Normalize(vmin=vmin, vmax=vmax))
p1  = ax1.get_position()
cax = fig.add_axes([p1.x0 + p1.width * 0.10, p1.y0 - 0.062,
                    p1.width * 0.80, 0.013])
cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
cb.set_label("Mean LST (°C)", fontsize=7)
cb.ax.tick_params(labelsize=6)
cb.outline.set_linewidth(0.4)

# ── (b) Dominant variable ───────────────────────────────────────────────────
ax2 = axes[1]

# Same municipality background as panel (a)
bnd.plot(ax=ax2, color=CITY_BG, edgecolor="none", zorder=0)

# Sectors without pixels first, so the coloured ones always sit on top
sec[nodata].plot(ax=ax2, color=NODATA_COLOR, edgecolor="none", zorder=1)

counts = sec.loc[~nodata, DRIVER_COL].value_counts()
present = [d for d in DRIVER_ORDER if d in counts.index]
present += [d for d in counts.index if d not in present]      # unforeseen names

for name in present:
    sel = sec.loc[~nodata & (sec[DRIVER_COL] == name)]
    if len(sel):
        sel.plot(ax=ax2, color=DRIVER_COLORS.get(name, "0.5"),
                 edgecolor="none", zorder=2)

urban.boundary.plot(ax=ax2, color=URBAN_COLOR, linewidth=1.1,
                    linestyle=URBAN_STYLE, path_effects=URBAN_PE, zorder=4)
bnd.boundary.plot(ax=ax2, edgecolor="black", linewidth=0.7, zorder=5)
ax2.set_aspect("equal")
ax2.axis("off")
ax2.set_xlim(*XLIM); ax2.set_ylim(*YLIM)

top_drv = counts.index[0] if len(counts) else "-"
ax2.set_title(f"(b) Dominant heating variable\n"
              f"pixel argmax SHAP | most frequent: "
              f"{DRIVER_EN.get(top_drv, top_drv)} "
              f"({counts.iloc[0]/counts.sum()*100:.0f}%)",
              fontsize=8, fontweight="bold")

n_tot = int(counts.sum())
handles = [mpatches.Patch(color=DRIVER_COLORS.get(n, "0.5"),
                          label=f"{DRIVER_EN.get(n, n)} — "
                                f"{int(counts[n]):,} ({counts[n]/n_tot*100:.1f}%)")
           for n in present]
if nodata.any():
    handles.append(mpatches.Patch(color=NODATA_COLOR,
                                  label=f"No data ({int(nodata.sum()):,})"))
ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
           ncol=2, fontsize=6, frameon=False, handlelength=1.2,
           columnspacing=1.0, labelspacing=0.4)

# Reference lines shared by both panels
ref_handles = [
    mlines.Line2D([], [], color="black", linewidth=0.9,
                  label="Municipal boundary"),
    mlines.Line2D([], [], color=URBAN_COLOR, linewidth=1.4,
                  linestyle=URBAN_STYLE, label="Urban perimeter (PDE 2014)"),
]
fig.legend(handles=ref_handles, loc="lower center", bbox_to_anchor=(0.5, 0.004),
           ncol=2, fontsize=6.5, frameon=False)

fig.suptitle("São Paulo — Mean surface temperature and dominant heating variable "
             "by census sector", fontsize=9, fontweight="bold", y=1.02)

out_png = OD / f"mapa_LST_driver_variaveis_{MODEL_NAME}.png"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  {out_png.name}  ({out_png.stat().st_size/1024**2:.1f} MB)")


# =============================================================================
#%% SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("SUMMARY — 10b (sector maps, individual variables)")
print("=" * 65)
print(f"  Sectors mapped : {int((~nodata).sum()):,} / {len(sec):,}")
print(f"  Mean LST       : {lst.mean():.2f} °C  "
      f"(median {lst.median():.2f}, p95 {lst.quantile(0.95):.2f})")
print(f"  Colour range   : {vmin:.1f} – {vmax:.1f} °C  (p{PCT_LO})–(p{PCT_HI})")
print(f"\n  Dominant variable ({DRIVER_COL}):")
for name in present:
    print(f"    {DRIVER_EN.get(name, name):<24s} "
          f"{int(counts[name]):>6,}  ({counts[name]/n_tot*100:5.1f}%)  "
          f"median LST {sec.loc[sec[DRIVER_COL] == name, 'lst_mean'].median():5.2f} °C")
print(f"\n  Exported to    : {OD}")
print("=" * 65 + "\n")
