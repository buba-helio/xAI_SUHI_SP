# -*- coding: utf-8 -*-
"""
02_boxplots.py — UHI São Paulo
=====================================
Exploratory analysis of input rasters. Generates a 4×3 grid (A4) with
thumbnail of the full raster (SP boundary) + normalized boxplot
comparing all pixels vs São Paulo municipality only.

Run after 01_preflight_check.py confirms all files are
present and aligned.

Output → outputs/0_preprocessing/preflight_raster_boxplot_grid.png

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import textwrap
from pathlib import Path

# ── Allow imports from project root ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch as _Patch
import rasterio
import geopandas as gpd
from rasterio.features import rasterize as _rasterize
from rasterio.transform import rowcol

from config import (
    RASTER_FILES, TARGET, BOUNDARY_PATH, OUTPUT_DIR,
    RESAMPLING_METHODS, LABELS, LABELS_SHORT
)

# Windows consoles often default to a legacy code page that cannot encode the
# ✓ glyphs printed below — force UTF-8 and degrade instead of raising
# UnicodeEncodeError.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#%% 1) Load all rasters

print("\n" + "="*65)
print("Exploratory Data Analysis — Boxplots + Thumbnails — UHI São Paulo")
print("="*65)

raster_data = {}   # {name: (array, nodata)}

with rasterio.open(RASTER_FILES[TARGET]) as ref:
    ref_crs       = ref.crs
    ref_transform = ref.transform
    ref_shape     = (ref.height, ref.width)
    ref_nodata    = ref.nodata

print("\nLoading rasters...")
for name, path in RASTER_FILES.items():
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        nd  = src.nodata
    raster_data[name] = (arr, nd)
    print(f"  {name:<22} ✓")

#%% 2) Load SP boundary + build mask

print("\nLoading municipal boundary...")
boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs.to_epsg() != ref_crs.to_epsg():
    boundary = boundary.to_crs(ref_crs)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=ref_shape, transform=ref_transform,
    fill=0, dtype="uint8", all_touched=False
).astype(bool)
print(f"  SP mask: {sp_mask.sum():,} pixels inside the municipality")

#%% 3) Plot — grade 3×5 thumbnail + boxplot

MAX_SAMPLE    = 200_000
rng_eda       = np.random.default_rng(42)

CMAPS = {
    "LST":                "hot_r",
    "DEM":                "terrain",
    "Slope":              "YlOrRd",
    "CosAspect":          "coolwarm",
    "MNDWI":              "Blues",
    "Albedo":             "gray",
    "BuildUpHeight":      "Reds",
    "TreeCanopyCover":    "Greens",
    "BuiltUpSurface":     "OrRd",
    "NonTreeVegCover":    "YlGn",
}


def boundary_to_pixel_lines(boundary_gdf, transform):
    """Convert boundary geometries to pixel coordinates."""
    lines = []
    for geom in boundary_gdf.geometry:
        if geom.geom_type == "Polygon":
            coords = list(geom.exterior.coords)
            rows, cols = rowcol(transform,
                                [c[0] for c in coords],
                                [c[1] for c in coords])
            lines.append((list(cols), list(rows)))
        elif geom.geom_type == "MultiPolygon":
            for part in geom.geoms:
                coords = list(part.exterior.coords)
                rows, cols = rowcol(transform,
                                    [c[0] for c in coords],
                                    [c[1] for c in coords])
                lines.append((list(cols), list(rows)))
    return lines


def plot_raster_boxplot_grid(raster_data, boundary_gdf, transform,
                              sp_mask, title, savepath):
    var_names     = list(raster_data.keys())
    boundary_lines = boundary_to_pixel_lines(boundary_gdf, transform)

    # 4×3 grid — height auto-fits content
    fig = plt.figure(figsize=(8.27, 9.5))

    outer = gridspec.GridSpec(
        4, 3,
        figure=fig,
        hspace=0.25,
        wspace=0.12,
        left=0.02, right=0.98,
        top=0.945, bottom=0.04
    )

    for idx, var in enumerate(var_names):
        if idx >= 12:
            break

        row = idx // 3
        col = idx % 3

        inner = gridspec.GridSpecFromSubplotSpec(
            2, 2,
            subplot_spec=outer[row, col],
            hspace=0.02, wspace=0.03,
            height_ratios=[10, 1],
            width_ratios=[2, 1]
        )
        ax_img = fig.add_subplot(inner[0, 0])
        ax_box = fig.add_subplot(inner[0, 1])
        cbar_ax = fig.add_subplot(inner[1, 0])
        # inner[1, 1] is left empty — matches colorbar height, keeps alignment

        arr, nd = raster_data[var]

        # ── Thumbnail ─────────────────────────────────────────────────────
        display = arr.astype("float32").copy()
        if nd is not None:
            if np.issubdtype(arr.dtype, np.floating):
                display[np.isclose(display, nd, equal_nan=False)] = np.nan
            else:
                display[display == nd] = np.nan

        finite       = display[np.isfinite(display)]
        vmin, vmax   = (np.nanpercentile(finite, [2, 98])
                        if finite.size > 0 else (0, 1))

        im = ax_img.imshow(display, cmap=CMAPS.get(var, "viridis"),
                           vmin=vmin, vmax=vmax,
                           interpolation="nearest", aspect="equal")

        for px_cols, px_rows in boundary_lines:
            ax_img.plot(px_cols, px_rows, color="black",
                        linewidth=0.6, zorder=5)

        ax_img.set_xticks([]); ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_linewidth(0.3)

        # ── Colorbar below thumbnail ─────────────────────────────────────
        cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
        cb.ax.tick_params(labelsize=4, length=2, pad=1)
        cb.outline.set_linewidth(0.3)
        cb.set_ticks([vmin, vmax])
        cb.set_ticklabels([f"{vmin:.2g}", f"{vmax:.2g}"])

        # ── Normalized boxplot ───────────────────────────────────────────
        valid_all = arr[~np.isnan(arr)]
        if nd is not None:
            if np.issubdtype(arr.dtype, np.floating):
                valid_all = valid_all[~np.isclose(valid_all, nd, equal_nan=False)]
            else:
                valid_all = valid_all[valid_all != nd]

        valid_sp = arr[sp_mask & ~np.isnan(arr)]
        if nd is not None:
            if np.issubdtype(arr.dtype, np.floating):
                valid_sp = valid_sp[~np.isclose(valid_sp, nd, equal_nan=False)]
            else:
                valid_sp = valid_sp[valid_sp != nd]

        v_min = float(np.nanmin(valid_all))
        v_max = float(np.nanmax(valid_all))
        rng   = v_max - v_min if v_max != v_min else 1.0

        def norm_sample(a):
            s = (rng_eda.choice(a, MAX_SAMPLE, replace=False)
                 if a.size > MAX_SAMPLE else a)
            return (s - v_min) / rng

        plot_all = norm_sample(valid_all)
        plot_sp  = norm_sample(valid_sp if valid_sp.size > 0 else valid_all)

        bp = ax_box.boxplot(
            [plot_all, plot_sp],
            positions=[1, 1.3],
            vert=True, patch_artist=True,
            widths=0.12,
            showfliers=True,
            medianprops=dict(color="darkred", linewidth=1.0),
            whiskerprops=dict(linewidth=0.6),
            capprops=dict(linewidth=0.6),
            flierprops=dict(marker="o", markersize=0.6,
                            markerfacecolor="gray",
                            markeredgecolor="gray",
                            linewidth=0.0),
        )
        bp["boxes"][0].set(facecolor="steelblue", alpha=0.55)
        bp["boxes"][1].set(facecolor="darkorange", alpha=0.65)
        for flier in bp["fliers"]:
            flier.set_alpha(0.06)

        ax_box.set_xlim(0.78, 1.52)
        ax_box.set_ylim(-0.05, 1.05)
        ax_box.set_xticks([])
        ax_box.set_yticks([0, 0.5, 1.0])
        ax_box.set_yticklabels(["0", "0.5", "1"], fontsize=5)
        ax_box.tick_params(axis="y", direction="in", pad=-16, labelsize=5)
        ax_box.grid(True, alpha=0.25, axis="y", linewidth=0.3)
        for spine in ax_box.spines.values():
            spine.set_linewidth(0.3)

        # ── Label above cell ─────────────────────────────────────────
        label   = LABELS.get(var, var)
        wrapped = "\n".join(textwrap.wrap(label, width=36))
        ss_pos  = outer[row, col].get_position(fig)
        fig.text(
            (ss_pos.x0 + ss_pos.x1) / 2,
            ss_pos.y1 + 0.003,
            wrapped,
            ha="center", va="bottom",
            fontsize=6, fontweight="bold",
        )

    # ── Global legend ────────────────────────────────────────────────────
    fig.legend(handles=[
        _Patch(facecolor="steelblue",  alpha=0.55, label="All pixels"),
        _Patch(facecolor="darkorange", alpha=0.65, label="São Paulo"),
    ], loc="lower right", ncol=2, fontsize=6.5,
       frameon=True, bbox_to_anchor=(0.98, 0.0))

    plt.suptitle(title, fontweight="bold", fontsize=9, y=0.985)
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"\n  Saved: {savepath}")


print("\nGenerating raster grid + boxplot...")
(OUTPUT_DIR / "0_preprocessing").mkdir(parents=True, exist_ok=True)
plot_raster_boxplot_grid(
    raster_data,
    boundary_gdf=boundary,
    transform=ref_transform,
    sp_mask=sp_mask,
    title="Predictor Variables — Thumbnail + Normalized Boxplot "
          "(All pixels vs São Paulo)",
    savepath=OUTPUT_DIR / "0_preprocessing" / "preflight_raster_boxplot_grid.png"
)
