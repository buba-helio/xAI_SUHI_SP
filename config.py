# -*- coding: utf-8 -*-
"""
config.py — TCC UHI São Paulo
==============================
Central configuration file. All scripts import from here.
Edit ONLY this file when changing paths or parameters.

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""
from pathlib import Path

SEED = 123

ROOT = Path(__file__).resolve().parent
DATA_DIR     = ROOT / "data"

RASTER_FILES = {
    "LST":                DATA_DIR / "00_SaoPaulo_Mean_ST_2022-2025.tif",
    "DEM":                DATA_DIR / "1_SaoPaulo_Nasa_DEM.tif",
    "Slope":              DATA_DIR / "2_SaoPaulo_Slope_from_DEM.tif",
    "CosAspect":          DATA_DIR / "3_SaoPaulo_Cosine_Aspect_Solar_Corrected.tif",
    "NDVI":               DATA_DIR / "4_SaoPaulo_Mean_NDVI_2022-2025.tif",
    "NDVI_spatial_std":   DATA_DIR / "5_SaoPaulo_NDVI_Spatial_StdDev_kernel5px.tif",
    "MNDWI":              DATA_DIR / "6_SaoPaulo_Mean_MNDWI_2022-2025.tif",
    "Albedo":             DATA_DIR / "7_SaoPaulo_Mean_Albedo_2022-2025.tif",
    "Emissivity":         DATA_DIR / "8_SaoPaulo_Emissivity_ASTER_GED_band13.tif",
    "NDBI":               DATA_DIR / "9_SaoPaulo_Mean_NDBI_2022-2025.tif",
    "Imperviousness":     DATA_DIR / "10_SaoPaulo_ESA_Imperviousness_2021.tif",
    "NDMI":               DATA_DIR / "11_SaoPaulo_Mean_NDMI_2022-2025.tif",
    "GHSL_BuiltUpVolume": DATA_DIR / "12_SaoPaulo_GHSL_BuiltUpVolume_2020.tif",
    "GHSL_population":    DATA_DIR / "13_SaoPaulo_GHSL_Population_2020.tif",
    "LST_Range":          DATA_DIR / "14_SaoPaulo_LST_Range_2022-2025.tif",

}

TARGET = "LST"

LABELS_PT = {
    "LST":                "LST - Temperatura de Superfície (°C)",
    "DEM":                "DEM - Modelo Digital de Elevação (m)",
    "Slope":              "Declividade (°)",
    "CosAspect":          "Cosseno da Orientação Solar da Superfície",
    "NDVI":               "NDVI - Índice de Vegetação por Diferença Normalizada",
    "NDVI_spatial_std":   "Desvio Padrão Espacial do NDVI (150m)",
    "MNDWI":              "MNDWI - Índice de Água por Diferença Normalizada Modificado",
    "Albedo":             "Albedo",
    "Emissivity":         "Emissividade",
    "NDBI":               "NDBI - Índice de Diferença Normalizada de Áreas Construídas",
    "Imperviousness":     "Impermeabilidade do Solo (%)",
    "NDMI":               "NDMI - Índice de Umidade por Diferença Normalizada",
    "GHSL_BuiltUpVolume": "Volume Construído — (m³/ha)",
    "GHSL_population":    "Densidade Populacional — (hab/km²)",
    "LST_Range":          "Amplitude Térmica da LST (°C)",
}

LABELS_PT_SHORT = {
    "LST":                "LST",
    "DEM":                "DEM",
    "Slope":              "Declividade",
    "CosAspect":          "Cos(Aspecto)",
    "NDVI":               "NDVI",
    "NDVI_spatial_std":   "NDVIσ",
    "MNDWI":              "MNDWI",
    "Albedo":             "Albedo",
    "Emissivity":         "Emissividade",
    "NDBI":               "NDBI",
    "Imperviousness":     "Impermeab.",
    "NDMI":               "NDMI",
    "GHSL_BuiltUpVolume": "Vol. Construído",
    "GHSL_population":    "População",
    "LST_Range":          "ΔLST",
}

BOUNDARY_PATH = DATA_DIR / "SaoPaulo_City_Boundary_UTM23S.shp"

OUTPUT_DIR = ROOT / "outputs"


from rasterio.enums import Resampling

RESAMPLING_METHODS = {
    "GHSL_population":    Resampling.bilinear,
    "GHSL_BuiltUpVolume": Resampling.bilinear,
    "Imperviousness":     Resampling.bilinear,
    "Emissivity":         Resampling.bilinear,
}






# ─────────────────────────────────────────────────────────────────────────────
# SELF-CHECK — run this file directly to verify all paths resolve correctly
# In Spyder: open config.py and press F5
# In terminal: python config.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("CONFIG SELF-CHECK")
    print("="*60)
    print(f"\nProject root : {ROOT}")
    print(f"Data dir     : {DATA_DIR}")
    print(f"Output dir   : {OUTPUT_DIR}")

    print("\nRaster files:")
    all_ok = True
    for name, path in RASTER_FILES.items():
        exists = path.exists()
        status = "✓" if exists else "✗ NOT FOUND"
        print(f"  {name:<22} {status}")
        if not exists:
            all_ok = False

    print("\nBoundary shapefile:")
    exists = BOUNDARY_PATH.exists()
    print(f"  {'boundary':<22} {'✓' if exists else '✗ NOT FOUND'}")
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
