# -*- coding: utf-8 -*-
"""
14_shap_explorer.py — SHAP Explorer Interactive (Streamlit)
============================================================
Local app: draw polygon/rectangle → SHAP aggregation over the pixels inside.
To run: streamlit run 5_shap_explorer/14_shap_explorer.py
"""

import sys, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import geopandas as gpd
import streamlit as st
from streamlit_folium import st_folium
import folium
from folium.plugins import Draw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import cm
import shapely
from shapely.geometry import Polygon
from PIL import Image
import rasterio
from rasterio.warp import (transform_bounds, reproject, Resampling,
                           calculate_default_transform)
import io, time

from config import (OUTPUT_DIR, BOUNDARY_PATH, LABELS_SHORT, RASTER_FILES,
                    TARGET, SEED, MODEL_NAME, ZONING_PATH, URBAN_FIELD,
                    URBAN_VALUE, RF_N_ESTIMATORS_RESEARCH,
                    RF_N_ESTIMATORS_STREAMLIT)

st.set_page_config(layout="wide",
                   page_title="xAI & SUHI — São Paulo | SHAP Explorer")
st.title("🗺️ xAI and Surface Urban Heat Islands in São Paulo")
st.caption("SHAP Explorer — pixel-level attribution of the LST drivers over the "
           "urban area")

SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"

# Top of the LST colour ramp (°C). 
LST_VMIN = 20.0
LST_VMAX = 50.0

# ── LST σ-band layer (1_lst_uhi_identification/03_urban_rural_lst.py) ──
# Categorical raster on the LST grid: class 1-10 = 0.5σ bands of the urban LST
# z-score, 0 = nodata. The CSV written next to it carries the class labels,
# their LST bounds and the palette, so legend and colors stay in sync with the
# analysis instead of being duplicated here.
SIGMA_BANDS_DIR = OUTPUT_DIR / "1_lst_uhi_identification"
SIGMA_BANDS_TIF = SIGMA_BANDS_DIR / "lst_sigma_bands_urban.tif"
SIGMA_BANDS_CSV = SIGMA_BANDS_DIR / "lst_sigma_bands_urban.csv"
OVERLAY_SIGMA_PNG = SHAP_DIR / "overlay_LST_sigma.png"

# ── Priority layer (12_prioritization.py) ────────────────────────────────────
# Vector layer read from the parquet written by script 12. PRIORITY_THRESHOLD is
# only used for the legend text, so keep it in sync with THRESHOLD_C in 14.
PRIORITY_DIR       = OUTPUT_DIR / "4_risk" / "12_prioritization"
PRIORITY_PARQUET   = PRIORITY_DIR / "sectors_prioritization.parquet"
PRIORITY_THRESHOLD = 41.9
PRIORITY_ORDER     = ["High", "Medium", "Low", "None"]
PRIORITY_COLORS    = {"High": "#c0392b", "Medium": "#e67e22",
                      "Low": "#f1c40f", "None": "#dcdcdc"}
PRIORITY_FIELDS    = ["CD_SETOR", "priority", "LST_max",
                      "UHI_pixels", "vuln_demo_50", "vuln_econ_50"]

# The grey "None" class is 65% of the sectors and carries no information the
# LST overlay does not already show, yet it dominates the payload: sending all
# 27 k polygons inlines ~54 MB of GeoJSON into the map component on every
# rerun, which is what pushed a 1 GB free-tier container over its memory limit
# (the app died with an abnormal WebSocket closure while idle). The class is
# still counted in the legend, it is just not drawn.
PRIORITY_HIDDEN_GEOMETRY = ("None",)
# ~3 m snap: shared borders stay identical (no slivers) and the vertex count
# drops sharply without changing what is visible at city scale.
PRIORITY_SNAP_DEG = 3e-5

# Sector outlines are drawn only from this zoom on. The ~27 k polygons are
# always present.
SECTOR_STROKE_MIN_ZOOM = 15

# Geometry is simplified per class before it reaches the browser:

# =============================================================================
# AUTOMATIC OVERLAY PREPARATION (runs once if the files are missing)
# =============================================================================
def _sigma_palette():
    """class_id → RGBA. Palette from the 03 CSV export (fallback: embedded)."""
    if SIGMA_BANDS_CSV.exists():
        df = pd.read_csv(SIGMA_BANDS_CSV, encoding="utf-8-sig")
        return {int(r.class_id): tuple(int(r.color_hex[i:i + 2], 16)
                                       for i in (1, 3, 5)) + (255,)
                for r in df.itertuples()}
    try:
        with rasterio.open(SIGMA_BANDS_TIF) as src:
            return {int(k): tuple(v) for k, v in src.colormap(1).items()
                    if int(k) > 0}
    except Exception:      
        return {}


def _write_sigma_overlay(dst_transform, dst_w, dst_h):
    """Paint the σ-band classes onto the LST overlay grid (nearest neighbour).

    The raster is categorical, so bilinear resampling would invent classes
    between bands; nodata (class 0) stays fully transparent.
    """
    if not SIGMA_BANDS_TIF.exists():
        return
    palette = _sigma_palette()
    with rasterio.open(SIGMA_BANDS_TIF) as src:
        classes = src.read(1)
        src_transform, src_crs = src.transform, src.crs
        nodata = 0 if src.nodata is None else int(src.nodata)

    classes_wm = np.full((dst_h, dst_w), nodata, dtype=classes.dtype)
    reproject(source=classes, destination=classes_wm,
              src_transform=src_transform, src_crs=src_crs,
              dst_transform=dst_transform, dst_crs="EPSG:3857",
              resampling=Resampling.nearest,
              src_nodata=nodata, dst_nodata=nodata)

    rgba = np.zeros((dst_h, dst_w, 4), dtype="uint8")
    for class_id, color in palette.items():
        rgba[classes_wm == class_id] = color
    Image.fromarray(rgba, "RGBA").save(OVERLAY_SIGMA_PNG, "PNG")
    del classes, classes_wm, rgba; gc.collect()


@st.cache_resource
def ensure_overlays_ready():
    """Build the PNG overlays from the SHAP field if they do not exist yet."""
    needed = [SHAP_DIR / "coords_latlon.npy",
              SHAP_DIR / "overlay_LST.png",
              SHAP_DIR / "overlay_bounds.npy",
              SHAP_DIR / f"overlay_SHAP_DEM.png",
              SHAP_DIR / "overlay_lst_range.npy"]
    ramp_ok = False
    ramp_file = SHAP_DIR / "overlay_lst_range.npy"
    if ramp_file.exists():
        saved = np.load(ramp_file)
        ramp_ok = np.allclose(saved, [LST_VMIN, LST_VMAX])
    core_ready = all(p.exists() for p in needed) and ramp_ok
    sigma_ready = (not SIGMA_BANDS_TIF.exists()) or (
        OVERLAY_SIGMA_PNG.exists()
        and OVERLAY_SIGMA_PNG.stat().st_mtime >= SIGMA_BANDS_TIF.stat().st_mtime)
    if core_ready and sigma_ready:
        return  # already done
    if core_ready:
        with rasterio.open(RASTER_FILES[TARGET]) as src:
            dst_transform, dst_w, dst_h = calculate_default_transform(
                src.crs, "EPSG:3857", src.width, src.height, *src.bounds)
        _write_sigma_overlay(dst_transform, dst_w, dst_h)
        return

    st.sidebar.warning("Generating overlays (first run, ~2 min)...")
    progress = st.sidebar.progress(0, "Preparing...")

    data = np.load(SHAP_DIR / f"shap_full_urban_{MODEL_NAME}.npz")
    rows, cols = data["rows"], data["cols"]
    shap_full = data["shap_vals"].astype("float32")
    feat_names = list(data["feature_names"])

    progress.progress(10, "Converting coordinates...")
    REF_TIF = RASTER_FILES[TARGET]   
    with rasterio.open(REF_TIF) as src:
        transform = src.transform
        crs_wkt = src.crs.to_wkt()

    xs = transform.c + (cols.astype("float64") + 0.5) * transform.a
    ys = transform.f + (rows.astype("float64") + 0.5) * transform.e
    from rasterio.warp import transform as rio_transform
    lons, lats = rio_transform(crs_wkt, "EPSG:4326", xs, ys)
    coords_latlon = np.column_stack([lats, lons]).astype("float64")
    np.save(SHAP_DIR / "coords_latlon.npy", coords_latlon)

    # Reproject to Web Mercator (EPSG:3857) — native to Folium/Leaflet
    with rasterio.open(RASTER_FILES[TARGET]) as src_lst:
        src_transform = src_lst.transform
        src_crs_r = src_lst.crs
        src_h, src_w = src_lst.height, src_lst.width
        src_bounds = src_lst.bounds

    dst_crs = "EPSG:3857"
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs_r, dst_crs, src_w, src_h, *src_bounds)

    # Bounds in lat/lon for Folium (EPSG:4326)
    left_ll, bottom_ll, right_ll, top_ll = transform_bounds(
        str(src_crs_r), "EPSG:4326", *src_bounds)
    bounds_ll = [[bottom_ll, left_ll], [top_ll, right_ll]]
    np.save(SHAP_DIR / "overlay_bounds.npy", np.array(bounds_ll))

    progress.progress(30, "Generating LST overlay (reprojecting Web Mercator)...")
    with rasterio.open(RASTER_FILES[TARGET]) as src:
        lst_raster = src.read(1).astype("float32")
    lst_wm = np.full((dst_h, dst_w), np.nan, dtype="float32")
    reproject(source=lst_raster, destination=lst_wm,
              src_transform=src_transform, src_crs=src_crs_r,
              dst_transform=dst_transform, dst_crs=dst_crs,
              resampling=Resampling.bilinear)
    lst_copy = lst_wm.copy()
    lst_copy[~np.isfinite(lst_copy)] = np.nan
    lst_norm = np.clip((lst_copy - LST_VMIN) / (LST_VMAX - LST_VMIN), 0, 1)
    rgba_lst = cm.jet(lst_norm)   # blue = cold, red = hot
    rgba_lst[..., 3] = np.where(np.isnan(lst_copy), 0, 0.75)
    Image.fromarray((rgba_lst * 255).astype("uint8"), "RGBA").save(
        SHAP_DIR / "overlay_LST.png", "PNG")
    np.save(SHAP_DIR / "overlay_lst_range.npy", np.array([LST_VMIN, LST_VMAX]))
    del lst_raster, lst_wm, lst_copy; gc.collect()

    progress.progress(48, "Generating LST σ-band overlay...")
    _write_sigma_overlay(dst_transform, dst_w, dst_h)

    progress.progress(50, "Generating SHAP overlays (reprojecting Web Mercator)...")
    for fi in range(len(feat_names)):
        raster_utm = np.full((src_h, src_w), np.nan, dtype="float32")
        raster_utm[rows, cols] = shap_full[:, fi]
        raster_wm = np.full((dst_h, dst_w), np.nan, dtype="float32")
        reproject(source=raster_utm, destination=raster_wm,
                  src_transform=src_transform, src_crs=src_crs_r,
                  dst_transform=dst_transform, dst_crs=dst_crs,
                  resampling=Resampling.bilinear)
        vmax_s = float(np.nanpercentile(np.abs(raster_wm), 99)) or 0.01
        normed = np.clip(raster_wm / vmax_s, -1, 1)
        rgba = cm.RdBu_r((normed + 1) / 2)
        rgba[..., 3] = np.where(np.isnan(raster_wm), 0, 0.7)
        Image.fromarray((rgba * 255).astype("uint8"), "RGBA").save(
            SHAP_DIR / f"overlay_SHAP_{feat_names[fi]}.png", "PNG")
        progress.progress(50 + int((fi + 1) / len(feat_names) * 50))
    del shap_full; gc.collect()

    data.close()
    progress.empty()
    st.sidebar.success("✅ Overlays ready!")


def _make_colorbar_html(cmap_name, vmin, vmax, label, invert=False):
    """Build a horizontal colour bar as HTML for the sidebar."""
    cmap = plt.get_cmap(cmap_name)
    fig, ax = plt.subplots(figsize=(3, 0.25))
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),
                        cax=ax, orientation="horizontal")
    cbar.set_label(label, fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", transparent=True)
    plt.close(fig)
    buf.seek(0)
    return buf


@st.cache_data
def load_sigma_bands(mtime: float):
    """σ-band classes (label, LST bounds, colour) from the 03 CSV export."""
    if not SIGMA_BANDS_CSV.exists():
        return None
    df = pd.read_csv(SIGMA_BANDS_CSV, encoding="utf-8-sig")
    return df[["class_id", "label", "lst_min_c", "lst_max_c", "color_hex"]]


def _sigma_lst_span(row):
    """'34.6–36.5 °C' with open ends for the first/last band."""
    lo, hi = row.lst_min_c, row.lst_max_c
    if pd.isna(lo):
        return f"&lt; {hi:.1f} °C"
    if pd.isna(hi):
        return f"&gt; {lo:.1f} °C"
    return f"{lo:.1f}–{hi:.1f} °C"


@st.cache_resource
def load_priority_layer(_mtime: float):
    out = {"geojson": None, "counts": {}, "n": 0, "threshold": PRIORITY_THRESHOLD}
    if not PRIORITY_PARQUET.exists():
        return out

    gdf = gpd.read_parquet(PRIORITY_PARQUET, columns=PRIORITY_FIELDS + ["geometry"])
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:32723")
    gdf = gdf.to_crs("EPSG:4326")

    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    out["counts"] = gdf["priority"].value_counts().to_dict()
    out["n"] = len(gdf)

    # Keep only what the tooltip/style needs (smaller payload)
    gdf = gdf[["CD_SETOR", "priority", "LST_max", "geometry"]].copy()
    gdf["LST_max"] = gdf["LST_max"].round(1).fillna(-999)  # NaN is invalid JSON
    gdf["CD_SETOR"] = gdf["CD_SETOR"].astype(str)

    # Counts above cover every sector; only the meaningful classes are drawn.
    gdf = gdf[~gdf["priority"].isin(PRIORITY_HIDDEN_GEOMETRY)].copy()

    # Snap to a grid: shared borders stay identical, so no gaps or slivers.
    gdf["geometry"] = shapely.set_precision(gdf.geometry.values,
                                            grid_size=PRIORITY_SNAP_DEG)
    gdf = gdf[~gdf.geometry.is_empty]

    out["geojson"] = gdf.to_json(drop_id=True)
    return out


# =============================================================================
# CACHE
# =============================================================================
@st.cache_resource
def load_core():
    full = np.load(SHAP_DIR / f"shap_full_urban_{MODEL_NAME}.npz")
    shap_full = full["shap_vals"].astype("float32")
    lst_full  = full["lst"]
    rows_full = full["rows"].astype("int32")
    cols_full = full["cols"].astype("int32")
    feat_names = list(full["feature_names"])
    base_val = float(full["base_value"])
    full.close()

    coords = np.load(SHAP_DIR / "coords_latlon.npy")

    # Filter pixels with invalid LST or NaN SHAP (0.3% — clouds, water, edges).
    # Both conditions are needed: aggregations must never average over a water
    # pixel and return NaN.
    valid = np.isfinite(lst_full) & np.isfinite(shap_full).all(axis=1)
    if not valid.all():
        coords = coords[valid]
        shap_full = shap_full[valid]
        lst_full = lst_full[valid]
        rows_full = rows_full[valid]
        cols_full = cols_full[valid]

    return {
        "coords": coords,
        "shap_full": shap_full, "lst_full": lst_full,
        "rows_full": rows_full, "cols_full": cols_full,
        "feat_names": feat_names, "base_val": base_val,
        "labels": [LABELS_SHORT.get(f, f) for f in feat_names],
        "n_features": len(feat_names),
    }

@st.cache_resource
def load_features():
    """Feature values at the explained pixels, aligned to `coords`.

    Written by 6_deploy/build_streamlit_artifacts.py. This replaces the 420 MB
    raster checkpoint: the area panel and the slider ranges only ever needed
    the values *at the explained pixels*, never the full rasters, so a 27 MB
    matrix does the same job and lets the app run on a free tier.
    """
    with np.load(FEATURES_URBAN_NPY) as d:
        return d["X"]

@st.cache_resource
def load_boundaries():
    boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
    if boundary.crs and boundary.crs.to_epsg() != 4326:
        boundary = boundary.to_crs("EPSG:4326")
    zoning = gpd.read_file(ZONING_PATH)
    if zoning.crs and zoning.crs.to_epsg() != 4326:
        zoning = zoning.to_crs("EPSG:4326")
    urban = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]
    return boundary, urban

ensure_overlays_ready()

core = load_core()
coords = core["coords"]
feat_names, labels = core["feat_names"], core["labels"]
n_features, base_val = core["n_features"], core["base_val"]
rows_full, cols_full = core["rows_full"], core["cols_full"]
boundary, urban_zones = load_boundaries()

# Raster-derived feature matrix, loaded on demand (~27 MB, then cached)
rasters = None  # lazy load

# ── RF model + SHAP explainer (used by the waterfalls) ──────────────────────
MODEL_DIR = OUTPUT_DIR / "2_random_forest" / MODEL_NAME
RF_MODEL_PATH = MODEL_DIR / "rf_model.pkl"
FEATURE_STATS_NPY = SHAP_DIR / "feature_stats.npy"
FEATURES_URBAN_NPY = SHAP_DIR / "features_urban.npz"

# Deployed forest: RF_N_ESTIMATORS_STREAMLIT trees, a subset of the research
# forest (see config.py). .xz because the plain pickle exceeds GitHub's 100 MiB
# per-file cap.
RF_MODEL_LIGHT = MODEL_DIR / f"rf_model_{RF_N_ESTIMATORS_STREAMLIT}.pkl"
RF_MODEL_LIGHT_XZ = MODEL_DIR / f"rf_model_{RF_N_ESTIMATORS_STREAMLIT}.pkl.xz"


@st.cache_resource
def load_rf_model():
    """The forest behind the what-if panel and the waterfalls.

    The research runs use RF_N_ESTIMATORS_RESEARCH trees, but that forest needs
    ~2.1 GB resident — more than a free-tier deploy has. The shipped forest is
    the first RF_N_ESTIMATORS_STREAMLIT trees of the very same research model
    (not a refit), so a pixel's prediction stays within ~0.09 °C of it.
    """
    import lzma
    import pickle
    if RF_MODEL_LIGHT.exists():
        with open(RF_MODEL_LIGHT, "rb") as f:
            return pickle.load(f)
    if RF_MODEL_LIGHT_XZ.exists():
        with open(RF_MODEL_LIGHT_XZ, "rb") as f:
            return pickle.loads(lzma.decompress(f.read()))
    with open(RF_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def shap_waterfall(x_row):
    """Waterfall for ONE observation. Returns (fig, Explanation).

    The explainer is built and discarded per call on purpose. A TreeExplainer
    over this forest holds ~340 MB (shap pads its arrays to max_nodes x
    n_trees), so caching one alongside the model would push a free-tier deploy
    past its memory ceiling for the sake of ~1 s per interaction.
    """
    import gc
    import shap
    explainer = shap.TreeExplainer(load_rf_model())
    X = np.asarray(x_row, dtype="float32").reshape(1, -1)
    sv = np.asarray(explainer.shap_values(X))[0]
    expl = shap.Explanation(
        values=sv,
        base_values=float(np.ravel(explainer.expected_value)[0]),
        data=X[0],
        feature_names=list(labels),
    )
    del explainer
    gc.collect()
    fig = plt.figure(figsize=(7.8, 3.9))
    shap.plots.waterfall(expl, max_display=n_features, show=False)
    return plt.gcf(), expl

st.sidebar.header("🎨 Layers")

# LST legend
lst_range = np.load(SHAP_DIR / "overlay_lst_range.npy")
st.sidebar.image(
    _make_colorbar_html("jet", lst_range[0], lst_range[1],
                        "LST (°C) — blue = cold, red = hot"),
    use_container_width=True)

# LST σ-band legend — categorical, so swatches instead of a colour ramp
sigma_bands = load_sigma_bands(
    SIGMA_BANDS_CSV.stat().st_mtime if SIGMA_BANDS_CSV.exists() else 0.0)
if sigma_bands is not None:
    with st.sidebar.expander("LST σ-bands (0.5σ) — legend"):
        st.markdown(
            "".join(
                "<div style='display:flex;align-items:center;gap:7px;"
                "margin:2px 0'>"
                f"<span style='width:14px;height:14px;flex:0 0 auto;"
                f"background:{r.color_hex}'></span>"
                f"<span style='font-size:11px'>{r.label} "
                f"<span style='color:#888'>({_sigma_lst_span(r)})</span>"
                "</span></div>"
                for r in sigma_bands.itertuples()
            ),
            unsafe_allow_html=True,
        )

# SHAP feature + legend (the only control that still rebuilds the map)
feat_map = st.sidebar.selectbox(
    "Feature SHAP", labels,
    index=labels.index("DEM") if "DEM" in labels else 0, key="feat")
st.sidebar.image(
    _make_colorbar_html("RdBu_r", -1, 1, "SHAP (cooling ← → warming)"),
    use_container_width=True)

# Prioritisation legend
priority = load_priority_layer(
    PRIORITY_PARQUET.stat().st_mtime if PRIORITY_PARQUET.exists() else 0.0)
st.sidebar.caption(
    f"UHI pixel: LST > {priority['threshold']:g} °C, any pixel in the sector")
if priority["geojson"] is None:
    st.sidebar.error("Priority layer not found. Run 4_risk/12_prioritization.py "
                     f"to create {PRIORITY_PARQUET.name}.")
else:
    st.sidebar.markdown(
        "".join(
            "<div style='display:flex;align-items:center;gap:7px;margin:3px 0'>"
            f"<span style='width:16px;height:16px;flex:0 0 auto;background:"
            f"{PRIORITY_COLORS[n]};"
            + ("border:1px solid #9e9e9e;" if n == "None" else "")
            + f"'></span><span style='font-size:12px'><b>{n}</b> — "
            f"{priority['counts'].get(n, 0):,} sectors</span></div>"
            for n in PRIORITY_ORDER
        ),
        unsafe_allow_html=True,
    )
    st.sidebar.caption(
        "“None” sectors are counted but not drawn — omitting their geometry "
        "keeps the map payload inside the free tier's memory budget.")



def _sector_outline_js(map_name, layer_name, min_zoom):
    """Hook the sector outlines only from `min_zoom` onwards.
    setStyle runs only when the zoom crosses the threshold
    """
    return f"""
<script>
(function () {{
  var MIN_ZOOM = {min_zoom};
  var ON  = {{color: "#3d3d3d", weight: 0.8, opacity: 0.9}};
  var OFF = {{color: "none", weight: 0}};
  var current = null;

  function apply() {{
    var want = {map_name}.getZoom() >= MIN_ZOOM;
    if (want === current) return;
    current = want;
    var style = want ? ON : OFF;
    {layer_name}.options.style = style;   // keep resetStyle (mouseout) consistent
    {layer_name}.setStyle(style);
  }}

  function attach() {{
    if (typeof {map_name} === "undefined" || !{map_name}.on
        || typeof {layer_name} === "undefined") {{
      setTimeout(attach, 100);
      return;
    }}
    {map_name}.on("zoomend", apply);
    apply();
  }}
  attach();
}})();
</script>
"""


# =============================================================================
# MAP
# =============================================================================
overlay_bounds = np.load(SHAP_DIR / "overlay_bounds.npy")
img_bounds = [[overlay_bounds[0, 0], overlay_bounds[0, 1]],
              [overlay_bounds[1, 0], overlay_bounds[1, 1]]]

default_center = [float(overlay_bounds[:, 0].mean()),
                  float(overlay_bounds[:, 1].mean())]
m = folium.Map(
    location=st.session_state.get("map_center", default_center),
    zoom_start=st.session_state.get("map_zoom", 11),
    control_scale=True,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
)

# LST — on by default
folium.raster_layers.ImageOverlay(
    image=str(SHAP_DIR / "overlay_LST.png"), bounds=img_bounds,
    opacity=0.75, name="LST (°C)", mercator_project=False, show=True,
).add_to(m)

# LST σ-bands — categorical classes on the same grid, off by default
if OVERLAY_SIGMA_PNG.exists():
    folium.raster_layers.ImageOverlay(
        image=str(OVERLAY_SIGMA_PNG), bounds=img_bounds,
        opacity=0.75, name="LST σ-bands (0.5σ)", mercator_project=False,
        show=False,
    ).add_to(m)

# SHAP for the feature chosen in the sidebar — off by default
feat_key = feat_names[labels.index(feat_map)]
folium.raster_layers.ImageOverlay(
    image=str(SHAP_DIR / f"overlay_SHAP_{feat_key}.png"), bounds=img_bounds,
    opacity=0.75, name=f"SHAP — {feat_map}", mercator_project=False, show=False,
).add_to(m)

# Prioritisation — off by default
if priority["geojson"] is not None:
    prio_layer = folium.GeoJson(
        priority["geojson"],
        name="Prioritisation (sectors)",
        show=False,
        style_function=lambda feat: {
            "fillColor": PRIORITY_COLORS.get(feat["properties"]["priority"], "#dcdcdc"),
            "fillOpacity": 0.85, "color": "none", "weight": 0,
        },
        highlight_function=lambda feat: {
            "color": "white", "weight": 1.5, "fillOpacity": 0.95,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["CD_SETOR", "priority", "LST_max"],
            aliases=["Sector", "Priority", "Max LST (°C)"],
            labels=True, sticky=False,
        ),
        smooth_factor=1.0,
    )
    prio_layer.add_to(m)


folium.GeoJson(
    boundary.__geo_interface__, name="SP boundary",
    style_function=lambda x: {"color": "white", "weight": 2, "fill": False},
).add_to(m)

folium.GeoJson(
    urban_zones.__geo_interface__, name="Urban zone (PDE)",
    style_function=lambda x: {"color": "cyan", "weight": 1.5, "fill": False, "dashArray": "5 5"},
).add_to(m)

folium.LayerControl().add_to(m)

# Sector borders only from SECTOR_STROKE_MIN_ZOOM on (see _sector_outline_js)
if priority["geojson"] is not None:
    m.get_root().html.add_child(folium.Element(
        _sector_outline_js(m.get_name(), prio_layer.get_name(),
                           SECTOR_STROKE_MIN_ZOOM)))

draw = Draw(export=False, position="topleft",
            draw_options={"polyline": False, "rectangle": True, "circle": False,
                          "marker": False, "circlemarker": False,
                          "polygon": {"allowIntersection": False, "showArea": True}},
            edit_options={"polygon": {"allowIntersection": False}})
m.add_child(draw)

st.subheader("📍 Map")
map_output = st_folium(m, width=None, height=550,
                       key="map",
                       returned_objects=["all_drawings"])

# Store centre/zoom after interaction
if map_output and map_output.get("center") and map_output.get("zoom"):
    st.session_state.map_center = [map_output["center"]["lat"], map_output["center"]["lng"]]
    st.session_state.map_zoom = map_output["zoom"]

# =============================================================================
# RESULTS — AGGREGATION OF THE PIXELS INSIDE THE DRAWN POLYGON
# =============================================================================
st.subheader("⬛ Area")
st.caption("Draw a rectangle or polygon on the map (⬛ at the top-left) — "
           "the statistics below cover the pixels inside it.")

area_feat_mean = None

drawings = (map_output or {}).get("all_drawings") or []
if not drawings:
    st.info("No area drawn yet")
else:
    geom = drawings[-1]["geometry"]
    coords_poly = geom["coordinates"][0]
    poly = Polygon([(c[0], c[1]) for c in coords_poly])

    # Vectorised point-in-polygon (shapely >= 2.0). coords columns are
    # [lat, lon], so x = lon = coords[:, 1] and y = lat = coords[:, 0].
    inside = shapely.contains_xy(poly, coords[:, 1], coords[:, 0])

    n_inside = int(inside.sum())
    if n_inside == 0:
        st.warning("No pixels in the area")
    else:
        shap_in = core["shap_full"][inside]
        lst_in = core["lst_full"][inside]
        rows_in = rows_full[inside]
        cols_in = cols_full[inside]
        st.caption(f"{n_inside:,} px | mean LST={lst_in.mean():.2f}°C")

        # Mean of raw features over ALL pixels in the area (same pixels as the
        # SHAP means below, so the two columns describe the same set).
        # load_features() is aligned to `coords`, so the same mask selects it.
        X_in = load_features()[inside]
        feat_mean = np.nanmean(X_in, axis=0).astype("float32")
        area_feat_mean = feat_mean

        mean_signed = shap_in.mean(axis=0)
        mean_abs = np.abs(shap_in).mean(axis=0)
        order_s = np.argsort(mean_abs)[::-1]

        fig_bar, ax_bar = plt.subplots(figsize=(5.2, 3))
        ax_bar.set_title(f"Polygon — {n_inside:,} pixels | Mean LST = {lst_in.mean():.2f} °C",
                         fontsize=9, fontweight="bold")
        colors_bar = ["#d62728" if mean_signed[i] >= 0 else "steelblue"
                      for i in order_s[::-1]]
        ytls_bar = [f"{labels[i]} = {feat_mean[i]:.3f}" for i in order_s[::-1]]
        ax_bar.barh(ytls_bar,
                    mean_signed[order_s[::-1]], color=colors_bar, alpha=0.85)
        ax_bar.axvline(0, color="gray", linewidth=0.6)
        ax_bar.set_xlabel("Mean SHAP (°C)", fontsize=7)
        ax_bar.tick_params(labelsize=5.5)
        ax_bar.grid(axis="x", alpha=0.3, linewidth=0.4)
        fig_bar.tight_layout()
        st.pyplot(fig_bar, use_container_width=False)
        plt.close(fig_bar)

        # Waterfall of the area's "mean pixel"
        with st.spinner("Computing the SHAP waterfall for the area's mean pixel..."):
            fig_wf, expl_a = shap_waterfall(feat_mean)
        base_a = float(np.ravel(expl_a.base_values)[0])
        pred_a = base_a + float(np.sum(expl_a.values))
        fig_wf.axes[0].set_title(
            f"Waterfall — mean pixel of the area  |  "
            f"base {base_a:.2f} → {pred_a:.2f} °C",
            fontsize=9, fontweight="bold")
        st.pyplot(fig_wf, use_container_width=False)
        plt.close(fig_wf)
        st.caption("Each bar is that variable's contribution to the prediction "
                   "of this mean pixel (sum of the bars + base value = predicted "
                   "LST). Because f(mean) ≠ mean(f), the total may differ "
                   f"from the area's mean LST ({lst_in.mean():.2f} °C).")

        df_area = pd.DataFrame({
            "Feature": labels,
            "Mean value": np.round(feat_mean, 3),
            "Mean SHAP (°C)": np.round(mean_signed, 4),
            "Mean |SHAP| (°C)": np.round(mean_abs, 4),
        }).sort_values("Mean |SHAP| (°C)", ascending=False)
        st.dataframe(df_area, use_container_width=True, height=320)

# =============================================================================
# WHAT-IF — HYPOTHETICAL PIXEL (one slider per variable → predicted LST)
# =============================================================================
# load_rf_model / MODEL_DIR are defined above (Area section), because the area
# waterfall uses the same model.
# because the area waterfall uses the same explainer.

@st.cache_resource
def feature_stats():
    """Median/p1/p99 of each feature over the urban pixels (slider range).

    Cached on disk: building it from the rasters is expensive, so the result is
    written once to feature_stats.npy and shipped with the app.
    """
    if FEATURE_STATS_NPY.exists():
        saved = np.load(FEATURE_STATS_NPY)
        return saved[0], saved[1], saved[2]

    r = load_features()
    rng = np.random.default_rng(SEED)
    n = min(20_000, len(rows_full))
    idx = rng.choice(len(rows_full), size=n, replace=False)
    v = r[idx].astype("float64")
    v = v[np.isfinite(v).all(axis=1)]
    stats = np.stack([np.median(v, axis=0),
                      np.percentile(v, 1, axis=0),
                      np.percentile(v, 99, axis=0)])
    np.save(FEATURE_STATS_NPY, stats)
    return stats[0], stats[1], stats[2]


@st.fragment
def what_if_panel():
    rf = load_rf_model()
    med, p01, p99 = feature_stats()

    # Reference: mean of the features in the drawn area (if any), otherwise the
    # median of the urban pixels — a "typical pixel" to compare against.
    if area_feat_mean is not None:
        ref, ref_label = np.asarray(area_feat_mean, dtype="float64"), "drawn area"
    else:
        ref, ref_label = np.asarray(med, dtype="float64"), "urban median"

    # NaN → median; values outside [p1, p99] → nearest bound (the slider
    # does not accept a starting value outside the range). X_ref and the
    # slider start use the same vector, so "ref" and the slider always agree.
    ref = np.where(np.isfinite(ref), ref, med)
    ref_clipped = np.clip(ref, p01, p99)
    n_clipped = int((ref_clipped != ref).sum())
    ref = ref_clipped

    # The slider key depends on the reference: drawing another area recreates
    # the sliders on the new reference instead of keeping the old position.
    ref_id = hashlib.md5(
        np.ascontiguousarray(ref.round(4)).tobytes()).hexdigest()[:8]

    X_ref = ref.reshape(1, -1).astype("float32")
    pred_ref = float(rf.predict(X_ref)[0])

    st.caption(f"Sliders start from the reference pixel ({ref_label}). The "
               "predicted LST is the RF output for a pixel with exactly these "
               "values; the other variables stay at the reference. "
               "It is a conditional model prediction, not a causal effect.")
    if n_clipped:
        st.caption(f"{n_clipped} reference variable(s) fall outside the "
                   "p1–p99 slider range and were clipped to the nearest "
                   "bound.")

    cols = st.columns(2)
    vals = {}
    for i, (fn, lab) in enumerate(zip(feat_names, labels)):
        lo, hi = float(p01[i]), float(p99[i])
        if hi <= lo:   # constant variable over the urban pixels: no slider
            vals[fn] = float(ref[i])
            cols[i % 2].caption(f"{lab}: {vals[fn]:.3f} (constante)")
            continue
        vals[fn] = cols[i % 2].slider(
            lab, lo, hi, float(ref[i]),
            step=(hi - lo) / 200, format="%.3f", key=f"wi_{fn}_{ref_id}")

    X_new = np.array([[vals[fn] for fn in feat_names]], dtype="float32")
    pred_new = float(rf.predict(X_new)[0])

    # One variable at a time, all the others at the reference
    X_oaa = np.tile(X_ref, (n_features, 1))
    for i in range(n_features):
        X_oaa[i, i] = vals[feat_names[i]]
    delta_oaa = rf.predict(X_oaa) - pred_ref

    tree_pred = np.array([t.predict(X_new)[0] for t in rf.estimators_])
    lo_t, hi_t = np.percentile(tree_pred, [10, 90])

    left_col, right_col = st.columns([1, 1.6])
    with left_col:
        st.metric("Predicted LST", f"{pred_new:.2f} °C",
                  f"{pred_new - pred_ref:+.2f} °C vs ref. ({pred_ref:.2f} °C)")
        st.caption(f"Between-tree spread (P10–P90): "
                   f"**{lo_t:.2f} – {hi_t:.2f} °C**")
        cover = sum(vals.get(k, 0.0) for k in
                    ("BuiltUpSurface", "TreeCanopyCover", "NonTreeVegCover"))
        if cover > 100:
            st.warning(f"Cover fractions add up to {cover:.0f}% — "
                       "that combination does not exist in the real world.")

    with right_col:
        # Waterfall: starts at the reference, applies each variable's isolated
        # effect and closes at pred_new with the leftover interaction (the RF is
        # not additive, so the sum of the isolated effects ≠ joint effect).
        order = np.argsort(np.abs(delta_oaa))
        step_lbl = [f"{labels[i]} = {vals[feat_names[i]]:.3f}" for i in order]
        step_val = delta_oaa[order]
        residual = (pred_new - pred_ref) - step_val.sum()

        fig_wi, ax_wi = plt.subplots(figsize=(5.6, 3.4))
        running = pred_ref
        for rank, v in enumerate(step_val):
            bar_left = running if v >= 0 else running + v
            ax_wi.barh(rank, abs(v), left=bar_left,
                       color="#d62728" if v >= 0 else "steelblue",
                       alpha=0.85, height=0.6)
            running += v
        ax_wi.barh(len(step_val), abs(residual),
                   left=running if residual >= 0 else running + residual,
                   color="#7f7f7f", alpha=0.7, height=0.6)
        ax_wi.set_yticks(range(len(step_val) + 1))
        ax_wi.set_yticklabels(step_lbl + ["relations between features"], fontsize=6.5)
        ax_wi.axvline(pred_ref, color="gray", linestyle=":",
                      label=f"ref = {pred_ref:.2f} °C")
        ax_wi.axvline(pred_new, color="black", linestyle="--",
                      label=f"predicted = {pred_new:.2f} °C")
        ax_wi.legend(fontsize=6)
        ax_wi.tick_params(labelsize=6)
        ax_wi.grid(axis="x", alpha=0.3, linewidth=0.4)
        ax_wi.set_xlabel("LST (°C)", fontsize=7)
        fig_wi.tight_layout()
        st.pyplot(fig_wi, use_container_width=False)
        plt.close(fig_wi)
        st.caption("Each bar is the predicted change from altering only that "
                   "variable (the others at the reference); the grey bar closes "
                   "the gap up to the prediction.")

    # ── SHAP waterfall of the hypothetical pixel ────────────────────────────
    st.markdown("**Waterfall SHAP — hypothetical pixel**")
    with st.spinner("Computing the SHAP decomposition..."):
        fig_wf, expl_w = shap_waterfall(X_new[0])
    base_w = float(np.ravel(expl_w.base_values)[0])
    total_w = base_w + float(np.sum(expl_w.values))
    fig_wf.axes[0].set_title(
        f"Waterfall — hypothetical pixel  |  "
        f"base {base_w:.2f} → {total_w:.2f} °C",
        fontsize=9, fontweight="bold")
    st.pyplot(fig_wf, use_container_width=False)
    plt.close(fig_wf)
    st.caption("Additive attribution of the model for this pixel: the sum of the "
               "bars plus the base value reconstructs the predicted LST. The chart "
               "above shows isolated effects (one variable at a time, the others "
               "at the reference); this one shows the decomposition of the whole pixel, "
               "with the interactions already distributed by SHAP.")


st.divider()
st.subheader("🧪 What-if — hypothetical pixel")
_MODEL_AVAILABLE = (RF_MODEL_LIGHT.exists() or RF_MODEL_LIGHT_XZ.exists()
                    or RF_MODEL_PATH.exists())
if not _MODEL_AVAILABLE:
    st.error("RF model not found. Run 6_deploy/build_streamlit_artifacts.py "
             f"to create {RF_MODEL_LIGHT_XZ.name}.")
elif st.toggle("Show what-if sliders", value=False,
               help="Loads the Random Forest on first activation (~200 MB); "
                    "the slider scale is cached on disk."):
    what_if_panel()

st.divider()
st.caption(
    f"{MODEL_NAME} | {n_features} features | base={base_val:.2f}°C | "
    f"{len(coords):,} urban pixels"
)

# Read from which artifact exists rather than from the model itself: loading
# the forest just to count its trees would defeat the lazy @st.cache_resource.
_DEPLOYED_TREES = (RF_N_ESTIMATORS_STREAMLIT
                   if (RF_MODEL_LIGHT.exists() or RF_MODEL_LIGHT_XZ.exists())
                   else RF_N_ESTIMATORS_RESEARCH)
if _DEPLOYED_TREES != RF_N_ESTIMATORS_RESEARCH:
    st.caption(
        f"ℹ️ What-if and waterfalls use a **{_DEPLOYED_TREES}-tree** forest (of the "
        f"{RF_N_ESTIMATORS_RESEARCH} behind the research results) so the app fits in "
        "a free tier's memory; predictions differ by ~0.09 °C on average. The SHAP "
        "layers and the aggregation table come from the full "
        f"{RF_N_ESTIMATORS_RESEARCH}-tree field and are unaffected."
    )

print(f'now just run: streamlit run 5_shap_explorer/14_shap_explorer.py')