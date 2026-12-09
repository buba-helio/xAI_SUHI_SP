# -*- coding: utf-8 -*-
"""
11 — Bivariate map of social vulnerability (census sectors)
============================================================
Classifies every census sector on two vulnerability axes and maps the 2 x 2
combination with a bivariate choropleth.

Axes (both binary, from the pre-computed top-50% percentile flags):

  Demographic (x, blue ramp)
    1 — vuln_demo_50 == False
    2 — vuln_demo_50 == True

  Economic (y, magenta ramp)
    1 — vuln_econ_50 == False
    2 — vuln_econ_50 == True


Input
  data/SP_sectors_vulnerability.gpkg   (layer: vulnerability)

Output → outputs/4_risk/11_bivariate/
  bivariate_vuln_demo_econ.png
  vuln_groups_sectors_population.csv   (sectors + population per group)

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import BOUNDARY_PATH, OUTPUT_DIR, SECTORS_GPKG, ZONING_PATH

# Windows consoles often default to a legacy code page that cannot encode the
# glyphs used below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "=" * 65)
print("11 — BIVARIATE MAP: DEMOGRAPHIC x ECONOMIC VULNERABILITY")
print("=" * 65)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

SRC = SECTORS_GPKG

SRC_LABEL   = "vulnerability"   # None -> first layer
OUT_NAME    = "bivariate_vuln_demo_econ.png"
URBAN_FIELD = "nm_perimetro_divisao_pde"   # PDE 2014 urban perimeter
URBAN_VALUE = "Zona Urbana"
MAP_CRS     = "EPSG:32723"        # UTM 23S: metric, keeps the shapes honest
DPI         = 300
FW          = 160 / 25.4          # 160 mm reference width

# 2 x 2 palette, row-major: index = (econ_level - 1) * 2 + (demo_level - 1)
#   A1 A2   economic level 1, demographic 1 -> 2
#   B1 B2   economic level 2
PALETTE = [
    "#E6E4D9", "#4385BE",
    "#CE5D97", "#44007A",
]
PALETTE_CELLS = ["A1", "A2", "B1", "B2"]

LEVEL_LABEL = {
    1: "1 — not in the most vulnerable 50%",
    2: "2 — in the most vulnerable 50%",
}

NODATA_COLOR = "0.60"    # only used if a sector's flags are missing

if not SRC.exists():
    raise FileNotFoundError(f"\n  File not found: {SRC}")

OUT_DIR = OUTPUT_DIR / "4_risk" / "11_bivariate"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / OUT_NAME


# =============================================================================
#%% 2) PALETTE
# =============================================================================

def hex_to_rgb(h):
    h = h.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Not a 6-digit hex colour: #{h}")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


print("\nPalette ...")
if len(PALETTE) != 4:
    raise ValueError(f"Expected 4 swatches for a 2 x 2 grid, got {len(PALETTE)}")
_RGB = [hex_to_rgb(c) for c in PALETTE]          # validates the hex strings
print("  OK — 4 swatches, row-major (A1..B2)")


# =============================================================================
#%% 3) LOAD AND CLASSIFY
# =============================================================================

print("\nLoading sectors ...")

sec = gpd.read_file(SRC, layer=SRC_LABEL) if SRC_LABEL else gpd.read_file(SRC)
print(f"  Sectors : {len(sec):,}")
print(f"  CRS     : {sec.crs.to_string()}")
print(f"  Layer   : {SRC_LABEL or '(first)'}")

DEMO_50, ECON_50 = "vuln_demo_50", "vuln_econ_50"

missing_cols = [c for c in (DEMO_50, ECON_50) if c not in sec.columns]
if missing_cols:
    raise KeyError(f"\n  Missing columns in {SRC.name}: {missing_cols}")

for c in (DEMO_50, ECON_50):
    n_null = int(sec[c].isna().sum())
    if n_null:
        print(f"  Note: {n_null} sector(s) with null {c}")

# Binary axes: level 2 = in the most vulnerable 50%, level 1 = not.
demo_lvl = np.where(sec[DEMO_50] == True, 2, 1)                  # noqa: E712
econ_lvl = np.where(sec[ECON_50] == True, 2, 1)                  # noqa: E712

# Nullable dtypes would leave None here; keep such sectors out of the palette
incomplete = pd.isna(sec[DEMO_50]) | pd.isna(sec[ECON_50])
if incomplete.any():
    demo_lvl = np.where(incomplete, 0, demo_lvl)
    econ_lvl = np.where(incomplete, 0, econ_lvl)

biv = (econ_lvl - 1) * 2 + (demo_lvl - 1)          # 0..3, -1 when incomplete
biv = np.where(incomplete, -1, biv)

sec = sec.assign(demo_level=demo_lvl, econ_level=econ_lvl, biv_class=biv)

print("\nCross-tabulation (sectors):")
xt = pd.crosstab(sec["demo_level"], sec["econ_level"],
                 rownames=["demo"], colnames=["econ"], margins=True)
print(xt.to_string())


# =============================================================================
#%% 4) FIGURE
# =============================================================================

print("\nPlotting ...")

disp = sec.to_crs(MAP_CRS) if sec.crs != MAP_CRS else sec.copy()
xmin, ymin, xmax, ymax = disp.total_bounds
map_ar = (ymax - ymin) / (xmax - xmin)             # height / width

TOP, BOTTOM = 0.930, 0.015

FIG_W = 7.4
FIG_H = FIG_W * map_ar / (TOP - BOTTOM)

fig = plt.figure(figsize=(FIG_W, FIG_H))

# ── map ─────────────────────────────────────────────────────────────────────
ax = fig.add_axes([0.0, BOTTOM, 1.0, TOP - BOTTOM])

if (sec["biv_class"] == -1).any():
    disp[disp["biv_class"] == -1].plot(ax=ax, color=NODATA_COLOR,
                                       edgecolor="none", zorder=1)

for k, colour in enumerate(PALETTE):
    sel = disp[disp["biv_class"] == k]
    if len(sel):
        sel.plot(ax=ax, color=colour, edgecolor="none", zorder=2)

bnd = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if bnd.crs != disp.crs:
    bnd = bnd.to_crs(disp.crs)
bnd.boundary.plot(ax=ax, edgecolor="black", linewidth=0.4, zorder=5)

zoning = gpd.read_file(ZONING_PATH)
if zoning.crs != disp.crs:
    zoning = zoning.to_crs(disp.crs)
urban = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]
if urban.empty:
    raise RuntimeError(
        f"No '{URBAN_VALUE}' features in {ZONING_PATH.name} — check {URBAN_FIELD}."
    )
urban.boundary.plot(ax=ax, color="black", linewidth=1.0,
                    linestyle="solid", zorder=6)

ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_title("(a) Bivariate vulnerability of census sectors",
             fontsize=8, fontweight="bold", loc="left")

# ── 2 x 2 legend card, overlaid in the bottom-right corner ──────────────────
LEG_FRAC_W     = 0.30
LEG_X0, LEG_X1 = -1.45, 2.15
LEG_Y0, LEG_Y1 = -1.75, 2.75     # grid + axis titles + caption + line key
LEG_W, LEG_H   = LEG_X1 - LEG_X0, LEG_Y1 - LEG_Y0
leg_h_in       = LEG_FRAC_W * FIG_W * (LEG_H / LEG_W)

# Sits in the bottom-right corner, lifted 10% of the figure height
axL = fig.add_axes([1.0 - 0.012 - LEG_FRAC_W, 0.012 + 0.10,
                    LEG_FRAC_W, leg_h_in / FIG_H])
axL.set_xlim(LEG_X0, LEG_X1)
axL.set_ylim(LEG_Y0, LEG_Y1)
axL.set_aspect("equal", adjustable="box")
axL.set_facecolor("white")
axL.set_xticks([]); axL.set_yticks([])
for sp in axL.spines.values():
    sp.set_visible(False)

counts = pd.crosstab(sec["demo_level"], sec["econ_level"]).reindex(
    index=[1, 2], columns=[1, 2], fill_value=0
)

for i in range(2):          # y = economic level (bottom to top)
    for j in range(2):      # x = demographic level (left to right)
        c = PALETTE[i * 2 + j]
        axL.add_patch(Rectangle((j, i), 1, 1, facecolor=c,
                                edgecolor="white", linewidth=1.0))
        n = int(counts.iloc[j, i])      # rows = demo, cols = econ
        if n:
            r, g, b = hex_to_rgb(c)
            lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255
            axL.text(j + 0.5, i + 0.5, f"{n:,}", ha="center", va="center",
                     fontsize=5.5, color="white" if lum < 0.55 else "0.25")

# Level numbers and axis titles are drawn in data coordinates, so the whole
# legend — grid, numbers and captions — stays inside the white card.
for k in range(2):
    axL.text(k + 0.5, -0.14, str(k + 1), ha="center", va="top",
             fontsize=6.5, color="0.25")
    axL.text(-0.14, k + 0.5, str(k + 1), ha="right", va="center",
             fontsize=6.5, color="0.25")

axL.text(1.0, -0.45, "Demographic vulnerability\n(vuln_demo_50)",
         ha="center", va="top", fontsize=7, color="0.10", linespacing=1.35)
axL.text(-0.62, 1.0, "Economic vulnerability (vuln_econ_50)",
         ha="center", va="center", rotation=90, fontsize=7, color="0.10")
axL.text(0, 2.20, "(b) Class combination", ha="left", va="bottom",
         fontsize=8, fontweight="bold")
axL.text(-1.35, -1.05, "1 = not in the most vulnerable 50%\n"
                       "2 = most vulnerable 50%",
         ha="left", va="top", fontsize=5.8, color="0.25", linespacing=1.35)

# Reference-line key for the map outline
axL.plot([-1.35, -0.70], [-1.50, -1.50], color="black", linewidth=1.0,
         solid_capstyle="butt", clip_on=False)
axL.text(-0.55, -1.50, "Urban area of São Paulo (PDE 2014)",
         ha="left", va="center", fontsize=6, color="0.15")

fig.suptitle("São Paulo — bivariate social vulnerability by census sector\n"
             "Demographic vs economic, 2 x 2 classes",
             fontsize=9, fontweight="bold", y=1.015)

fig.savefig(OUT_PNG, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"  {OUT_PNG.name}  ({OUT_PNG.stat().st_size/1024**2:.1f} MB)")
print(f"  {OUT_PNG}")


# =============================================================================
#%% SUMMARY
# =============================================================================

n = len(sec)
print("\n" + "=" * 65)
print("SUMMARY — 11 (bivariate map)")
print("=" * 65)
print(f"  Sectors        : {n:,}")
print(f"  Incomplete     : {int(incomplete.sum()):,}")

print("\n  Levels — demographic:")
for lv in (1, 2):
    k = int((demo_lvl == lv).sum())
    print(f"    {LEVEL_LABEL[lv]:<40s} {k:>7,}  ({k/n*100:5.1f}%)")

print("\n  Levels — economic:")
for lv in (1, 2):
    k = int((econ_lvl == lv).sum())
    print(f"    {LEVEL_LABEL[lv]:<40s} {k:>7,}  ({k/n*100:5.1f}%)")

print("\n  Cells (demo x econ) — sectors and share of the city:")
for j in (1, 2):
    for i in (1, 2):
        k = int(counts.iloc[j - 1, i - 1])
        print(f"    demo {j} x econ {i}  {PALETTE[(i-1)*2 + (j-1)]}  "
              f"{k:>7,}  ({k/n*100:5.1f}%)")

both_high = int(counts.loc[2, 2])
print(f"\n  Both most vulnerable (demo 2 x econ 2): {both_high:,} "
      f"({both_high/n*100:.1f}% of the city)")
print("=" * 65 + "\n")


# =============================================================================
#%% 5) EXPORT — SECTORS AND POPULATION PER VULNERABILITY GROUP
# =============================================================================

print("\n" + "=" * 65)
print("EXPORT — SECTORS AND POPULATION PER VULNERABILITY GROUP")
print("=" * 65)

POP_FIELD = "v0001"        # IBGE 2022 total residents per census sector
if POP_FIELD not in sec.columns:
    raise KeyError(
        f"\n  Population column '{POP_FIELD}' not found in {SRC.name}.\n"
        f"  Available columns: {list(sec.columns)}"
    )

print(f"\n  Population field: {POP_FIELD}")

demo_flag = sec[DEMO_50].fillna(False).to_numpy(dtype=bool)
econ_flag = sec[ECON_50].fillna(False).to_numpy(dtype=bool)
pop       = pd.to_numeric(sec[POP_FIELD], errors="coerce").fillna(0.0)


GROUPS = [
    ("Demographic only", f"{DEMO_50} = True, {ECON_50} = False",
     demo_flag & ~econ_flag),
    ("Economic only",    f"{DEMO_50} = False, {ECON_50} = True",
     ~demo_flag & econ_flag),
    ("Both",             f"{DEMO_50} = True, {ECON_50} = True",
     demo_flag & econ_flag),
    ("Neither",          f"{DEMO_50} = False, {ECON_50} = False",
     ~demo_flag & ~econ_flag),
]

n_total   = len(sec)
pop_total = float(pop.sum())

rows = []
for group, rule, mask in GROUPS:
    n_g = int(mask.sum())
    p_g = float(pop[mask].sum())
    rows.append({
        "group":          group,
        "rule":           rule,
        "n_sectors":      n_g,
        "pct_sectors":    round(100 * n_g / n_total, 2),
        "population":     int(round(p_g)),
        "pct_population": (round(100 * p_g / pop_total, 2)
                           if pop_total else np.nan),
    })


if sum(r["n_sectors"] for r in rows) != n_total:
    raise AssertionError("Group masks do not partition the sectors")

rows.append({
    "group":          "Total",
    "rule":           "",
    "n_sectors":      n_total,
    "pct_sectors":    100.0,
    "population":     int(round(pop_total)),
    "pct_population": 100.0 if pop_total else np.nan,
})

df_groups = pd.DataFrame(rows)
csv_path  = OUT_DIR / "vuln_groups_sectors_population.csv"
df_groups.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\n  Sectors and population per group:")
print(df_groups.to_string(index=False))
print(f"\n  Saved: {csv_path.name}  ({csv_path.stat().st_size/1024:.1f} KB)")

if incomplete.any():
    print(f"  Note: {int(incomplete.sum()):,} sector(s) had null flags; the "
          "missing flag was treated as False.")

print("=" * 65 + "\n")
