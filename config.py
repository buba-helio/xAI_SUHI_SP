# -*- coding: utf-8 -*-
"""
config.py — xAI and Surface Urban Heat Islands, São Paulo
==============================
Central configuration file. All scripts import from here.
Edit ONLY this file when changing paths or parameters.

Author : Helio
Project: xAI and Surface Urban Heat Islands in São Paulo
"""
import os
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent

# Vectors (boundary, zoning) and the active modelling rasters share one folder.
DATA_DIR     = ROOT / "data"

# Active modelling rasters. Native 30 m grid — all ten layers share the LST
# raster's CRS, transform and shape, so the pipeline resamples nothing.
RASTER_DIR   = DATA_DIR

RASTER_FILES = {
    "LST":                RASTER_DIR / "00_SaoPaulo_Median_ST_Summers_2022-2026.tif",
    "Albedo":             RASTER_DIR / "1_SaoPaulo_Median_Albedo_Summers_2022-2026.tif",
    "BuiltUpSurface":     RASTER_DIR / "2_SaoPaulo_GHSL_BuiltUpSurface_Percent_2025.tif",
    "BuildUpHeight":      RASTER_DIR / "3_SaoPaulo_GHSL_ANBH_30m_bilinear_2018.tif",
    "TreeCanopyCover":    RASTER_DIR / "4_SaoPaulo_TreeClassProbability_Median_Summers_2022_2026.tif",
    "NonTreeVegCover":    RASTER_DIR / "5_SaoPaulo_NonTreeVegetationClassProbability_Median_Summers_2022_2026.tif",
    "DEM":                RASTER_DIR / "6_SaoPaulo_Nasa_DEM.tif",
    "Slope":              RASTER_DIR / "7_SaoPaulo_Slope_from_DEM.tif",
    "CosAspect":          RASTER_DIR / "8_SaoPaulo_Cosine_Aspect_Solar_Corrected.tif",
    "MNDWI":              RASTER_DIR / "9_SaoPaulo_Median_MNDWI_Summers_2022-2026.tif",
}

TARGET = "LST"

# ── Canonical feature lists ──────────────────────────────────────────────────
# Derived from RASTER_FILES so that adding, renaming or removing a raster
# propagates to every script instead of leaving stale hardcoded names behind.
PREDICTORS = [name for name in RASTER_FILES if name != TARGET]

# Topographic context — cannot be changed by urban intervention
TOPO_FEATURES = ["DEM", "Slope", "CosAspect"]

# Water index: source of the water mask (see build_water_mask), not a predictor
WATER_FEATURE = "MNDWI"

# Predictors used by the modelling / CV scripts
MODEL_PREDICTORS = [f for f in PREDICTORS if f != WATER_FEATURE]

# Directly actionable predictors (surface properties, no topography, no water)
ACTIONABLE_PREDICTORS = [f for f in MODEL_PREDICTORS if f not in TOPO_FEATURES]

# Model identity — single source of truth for artifact names and figure labels.
# Named after the feature set it was trained on (config.MODEL_PREDICTORS), not
# after a count or an analysis variant, so it cannot drift when the set changes.
MODEL_NAME  = "AllPredictors"
MODEL_LABEL = f"Full model ({len(MODEL_PREDICTORS)} predictors)"

# ── Forest size ──────────────────────────────────────────────────────────────
# 300 estimators is the research model: every number in the thesis comes from
# it. The Streamlit explorer ships a lighter cut of the SAME trees (they are
# not retrained, so predictions stay comparable) because the deployed free tier
# only has ~1 GB of RAM, and the 300-tree forest alone needs ~2.1 GB resident.
# Measured cost of the cut: R² 0.8871 vs 0.8878, mean |Δpred| 0.087 °C.
# Leave both at 300 to reproduce the published results.
RF_N_ESTIMATORS_RESEARCH  = 300
RF_N_ESTIMATORS_STREAMLIT = 50

# Physical domains used to collapse the predictors into interpretable
# dimensions. SHAP is additive, so a dimension's SHAP is the sum of its
# members' SHAP: still in °C, and the groups still add up to the pixel's total
# deviation from the model base value.
FEATURE_GROUPS = {
    "Morphology":  ["BuiltUpSurface", "BuildUpHeight"],
    "Surface":     ["Albedo"],
    "Green cover": ["TreeCanopyCover", "NonTreeVegCover"],
    "Topography":  TOPO_FEATURES,
}

LABELS = {
    "LST":                "LST — Land Surface Temperature (°C)",
    "MNDWI":              "MNDWI — Modified Normalized Difference Water Index",
    "Albedo":             "Albedo",
    "BuiltUpSurface":     "Built Surface — GHSL (%)",
    "BuildUpHeight": "Average Net Building Height — (m)",
    "TreeCanopyCover":    "Average Tree Canopy Cover probability— (%)",
    "NonTreeVegCover":    "Average Non-Tree Vegetation Cover probability— (%)",
    "DEM":                "DEM — Digital Elevation Model (m)",
    "Slope":              "Slope (°)",
    "CosAspect":          "Cosine of Surface Solar Orientation",
}

LABELS_SHORT = {
    "LST":                "LST",
    "MNDWI":              "MNDWI",
    "Albedo":             "Albedo",
    "BuiltUpSurface":     "Built Surface",
    "BuildUpHeight":      "Average Net Building Height",
    "TreeCanopyCover":    "Canopy Cover",
    "NonTreeVegCover":    "Non-Tree Veg.",
    "DEM":                "DEM",
    "Slope":              "Slope",
    "CosAspect":          "Cos(Aspect)",
}

BOUNDARY_PATH = DATA_DIR / "SaoPaulo_City_Boundary_UTM23S.shp"
ZONING_PATH   = DATA_DIR / "geoportal_pde2014_v_zu_zr_01a_map_v2.geojson"

# PDE 2014 perimeter layer: features whose URBAN_FIELD equals URBAN_VALUE
# define the urban zone used as the analysis mask by the SHAP and risk scripts.
URBAN_FIELD = "nm_perimetro_divisao_pde"
URBAN_VALUE = "Zona Urbana"

# Census sectors (IBGE 2022) carrying the social vulnerability indicators.
# Source CRS is geographic (EPSG:4674) — reproject to the raster CRS before
# any spatial overlay with the 30 m modelling grid.
SECTORS_PATH  = DATA_DIR / "SP_sectors_vulnerability.parquet"

# Same sectors as a GeoPackage, with the vulnerability flags as real booleans
# (used by the bivariate vulnerability maps).
SECTORS_GPKG  = DATA_DIR / "SP_sectors_vulnerability.gpkg"

# ── Census 2022 raw inputs (IBGE) ────────────────────────────────────────────
# Consumed by 0_preprocessing/00_census_vulnerability.py, which rebuilds
# SECTORS_PATH and SECTORS_GPKG above. These IBGE files are Brazil-wide
# (~290 MB in total), so they are not versioned here: drop them in
# data/raw/censo2022/ or set the CENSUS_RAW_DIR environment variable to the
# folder that holds them.
CENSUS_RAW_DIR = Path(os.environ.get("CENSUS_RAW_DIR",
                                     DATA_DIR / "raw" / "censo2022"))

CENSUS_MESH_GPKG  = CENSUS_RAW_DIR / "SP_setores_CD2022.gpkg"
CENSUS_DEMO_CSV   = CENSUS_RAW_DIR / "Agregados_por_setores_demografia_BR.csv"
CENSUS_INCOME_CSV = CENSUS_RAW_DIR / "Agregados_por_setores_renda_responsavel_BR.csv"

CENSUS_MUNICIPALITY_CODE = "3550308"   # IBGE code — São Paulo municipality

OUTPUT_DIR = ROOT / "outputs"


from rasterio.enums import Resampling

# Fallback only: applied when a raster is not already on the LST grid. Every
# 30 m raster above shares the LST grid, so the pipeline currently resamples
# nothing and these entries are inert.
RESAMPLING_METHODS = {
    "BuiltUpSurface":     Resampling.bilinear,
    "NonTreeVegCover":    Resampling.bilinear,
    "TreeCanopyCover":    Resampling.bilinear,
    "BuildUpHeight":      Resampling.bilinear,
}

WATER_MNDWI_THRESH = 0.2   # MNDWI > 0.2 → water pixel (excluded from analyses)


NODATA_FILL: dict[str, float] = {
    "BuildUpHeight": 0.0,
}




def build_water_mask(ref_crs, ref_transform, ref_shape, threshold=None):
    """Boolean mask (True = water) from the MNDWI raster, warped to ``ref_shape``."""
    import numpy as np
    import rasterio
    from rasterio.vrt import WarpedVRT

    if threshold is None:
        threshold = WATER_MNDWI_THRESH

    with rasterio.open(RASTER_FILES["MNDWI"]) as src:
        aligned = (src.crs == ref_crs and src.transform == ref_transform
                   and src.shape == ref_shape)
        if aligned:
            mndwi = src.read(1).astype("float32")
        else:
            vrt_opts = dict(crs=ref_crs, transform=ref_transform,
                            width=ref_shape[1], height=ref_shape[0],
                            resampling=Resampling.nearest)
            with WarpedVRT(src, **vrt_opts) as vrt:
                mndwi = vrt.read(1).astype("float32")

    return np.isfinite(mndwi) & (mndwi > threshold)






# ─────────────────────────────────────────────────────────────────────────────
# SELF-CHECK — run this file directly to verify all paths resolve correctly
# In Spyder: open config.py and press F5
# In terminal: python config.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Windows consoles often default to a legacy code page that cannot encode
    # the ✓/✗ glyphs printed below — force UTF-8 and degrade instead of raising
    # UnicodeEncodeError.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("\n" + "="*60)
    print("CONFIG SELF-CHECK")
    print("="*60)
    print(f"\nProject root : {ROOT}")
    print(f"Data dir     : {DATA_DIR}")
    print(f"Raster dir   : {RASTER_DIR}")
    print(f"Output dir   : {OUTPUT_DIR}")

    print("\nRaster files:")
    all_ok = True
    for name, path in RASTER_FILES.items():
        exists = path.exists()
        status = "✓" if exists else "✗ NOT FOUND"
        print(f"  {name:<22} {status}")
        if not exists:
            all_ok = False

    print("\nGrid check (vs LST):")
    if all_ok:
        import rasterio

        with rasterio.open(RASTER_FILES[TARGET]) as ref:
            ref_crs, ref_transform, ref_shape = ref.crs, ref.transform, ref.shape
        print(f"  reference {RASTER_FILES[TARGET].name}")
        print(f"  {ref_shape[1]}×{ref_shape[0]} px @ {abs(ref_transform.a):.0f} m")

        for name, path in RASTER_FILES.items():
            with rasterio.open(path) as src:
                aligned = (src.crs == ref_crs and src.transform == ref_transform
                           and src.shape == ref_shape)
            print(f"  {name:<22} {'✓ aligned' if aligned else '⚠ needs resampling'}")

    print("\nBoundary shapefile:")
    exists = BOUNDARY_PATH.exists()
    print(f"  {'boundary':<22} {'✓' if exists else '✗ NOT FOUND'}")
    if not exists:
        all_ok = False

    print("\nCensus sector tables (00_census_vulnerability.py):")
    for _label, _path in (("parquet", SECTORS_PATH), ("gpkg", SECTORS_GPKG)):
        exists = _path.exists()
        print(f"  {_label:<22} {'✓' if exists else '✗ NOT FOUND'}")
        if not exists:
            all_ok = False

    print("\nOutput directory:")
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {OUTPUT_DIR}")
    else:
        print(f"  ✓ exists")

    print("\n" + "="*60)
    if all_ok:
        print("✓ All paths resolved. Safe to run the pipeline.")
    else:
        print("✗ Some files are missing. Check paths above before running.")
    print("="*60 + "\n")
