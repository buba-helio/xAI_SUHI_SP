# -*- coding: utf-8 -*-
"""
07_uhi_watershed.py — TCC UHI São Paulo
=========================================
Delineamento das Ilhas de Calor Urbanas (UHI) via segmentação watershed
aplicada ao raster LST. Script independente — carrega todos os insumos
diretamente dos arquivos de dados e exporta produtos prontos para o
script 08_shap_by_object.py.

Pipeline:
  1) Carregar raster LST (grid original) + limites e máscaras
  2) Calcular diferença de temperatura urbana × rural → CSV
  3) Watershed completo de SP (buffer 1000 m → suavização → seeds →
     watershed → máscara SP exata)
  4) Threshold 1.25σ urbano (sem água) — elimina pixels abaixo do limite
     e bacias com menos de 25 pixels
  5) Exportar TIFs no grid original (2985 × 2684):
       uhi_ids.tif           — ID de cada ilha (nodata fora)
       uhi_filtered.tif      — LST média da ilha (nodata fora)
       uhi_watershed_raw.tif — bacias brutas antes do threshold
       uhi_zscore.tif        — z-score LST para todos os pixels SP
  6) Exportar CSVs:
       urban_rural_stats.csv — comparação temperatura urbana × rural
       uhi_stats.csv         — estatísticas por ilha de calor

Pré-requisitos:
  config.py com RASTER_FILES["LST"], RASTER_FILES["MNDWI"],
  BOUNDARY_PATH e OUTPUT_DIR

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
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
from rasterio.mask import mask as rio_mask
from rasterio.features import rasterize as _rasterize
from scipy.ndimage import gaussian_filter, label as _label
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from config import RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR

print("\n" + "="*65)
print("07 — WATERSHED UHI — TCC UHI São Paulo")
print("="*65)


# =============================================================================
#%% 1) PARÂMETROS
# =============================================================================

BUFFER_M        = 1_000     # buffer externo ao perímetro SP (metros)
SIGMA_SMOOTH    = 2.0       # suavização Gaussian (pixels)
MIN_DISTANCE_PX = 7         # distância mínima entre seeds (~210 m)
SIGMA_THRESHOLD = 1.25      # threshold: mean_urban + 1.25 × std_urban
MIN_AREA_PX     = 25        # área mínima de objeto (pixels)
MNDWI_THRESH    = 0.2       # pixels com MNDWI > 0.2 excluídos da referência
STRUCT_4        = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=bool)
NODATA_OUT      = -9999.0

ZONING_PATH = ROOT / "data" / "geoportal_pde2014_v_zu_zr_01a_map_v2.geojson"
URBAN_FIELD = "nm_perimetro_divisao_pde"
URBAN_VALUE = "Zona Urbana"

OUT_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\nParâmetros:")
print(f"  Buffer SP          : {BUFFER_M} m")
print(f"  Suavização σ       : {SIGMA_SMOOTH} px")
print(f"  Distância mín seeds: {MIN_DISTANCE_PX} px (~{MIN_DISTANCE_PX*30} m)")
print(f"  Threshold          : mean_urban + {SIGMA_THRESHOLD}σ")
print(f"  Área mínima        : {MIN_AREA_PX} px")
print(f"  MNDWI (água)       : >{MNDWI_THRESH}")
print(f"  Saída              : {OUT_DIR}")


# =============================================================================
#%% 2) CARREGAR RASTER LST — GRID ORIGINAL
# =============================================================================

print("\nCarregando raster LST ...")

with rasterio.open(RASTER_FILES["LST"]) as src:
    lst_orig       = src.read(1).astype("float32")
    orig_transform = src.transform
    orig_crs       = src.crs
    orig_height    = src.height
    orig_width     = src.width
    orig_nodata    = src.nodata
    orig_meta      = src.meta.copy()

if orig_nodata is not None and np.issubdtype(lst_orig.dtype, np.floating):
    lst_orig_valid = np.isfinite(lst_orig) & ~np.isclose(lst_orig, orig_nodata)
else:
    lst_orig_valid = np.isfinite(lst_orig)

pixel_m = abs(orig_transform.a)

print(f"  Grid original : {orig_height} × {orig_width} px")
print(f"  CRS           : {orig_crs}")
print(f"  Pixel size    : {pixel_m:.1f} m")


# =============================================================================
#%% 3) MÁSCARAS NO GRID ORIGINAL
# =============================================================================

print("\nConstruindo máscaras espaciais ...")

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != orig_crs:
    boundary = boundary.to_crs(orig_crs)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=(orig_height, orig_width),
    transform=orig_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)

zoning = gpd.read_file(ZONING_PATH)
if zoning.crs != orig_crs:
    zoning = zoning.to_crs(orig_crs)
urban_zones = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]

urban_mask = _rasterize(
    [(geom, 1) for geom in urban_zones.geometry],
    out_shape=(orig_height, orig_width),
    transform=orig_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)

rural_mask = sp_mask & ~urban_mask

with rasterio.open(RASTER_FILES["MNDWI"]) as src_m:
    mndwi = src_m.read(1).astype("float32")
water_mask = np.isfinite(mndwi) & (mndwi > MNDWI_THRESH)

valid_sp    = sp_mask & lst_orig_valid
valid_urban = sp_mask & urban_mask & lst_orig_valid & ~water_mask
valid_rural = sp_mask & rural_mask & lst_orig_valid & ~water_mask
n_water_sp  = int((sp_mask & water_mask).sum())

print(f"  Pixels SP            : {valid_sp.sum():,}")
print(f"  Pixels urbanos (ref) : {valid_urban.sum():,}  "
      f"({valid_urban.sum()/valid_sp.sum()*100:.1f}% de SP, sem água)")
print(f"  Pixels rurais        : {valid_rural.sum():,}")
print(f"  Pixels água SP       : {n_water_sp:,}  "
      f"({n_water_sp/sp_mask.sum()*100:.1f}%)")


# =============================================================================
#%% 4) ESTATÍSTICAS URBANA × RURAL + Z-SCORE
# =============================================================================

print("\nCalculando estatísticas LST ...")

lst_mean_urban = float(lst_orig[valid_urban].mean())
lst_std_urban  = float(lst_orig[valid_urban].std())
lst_mean_rural = float(lst_orig[valid_rural].mean())
lst_std_rural  = float(lst_orig[valid_rural].std())
lst_mean_sp    = float(lst_orig[valid_sp].mean())
delta_ur       = lst_mean_urban - lst_mean_rural
threshold      = lst_mean_urban + SIGMA_THRESHOLD * lst_std_urban

print(f"  LST média urbana : {lst_mean_urban:.4f} °C")
print(f"  LST std urbana   : {lst_std_urban:.4f} °C")
print(f"  LST média rural  : {lst_mean_rural:.4f} °C")
print(f"  LST std rural    : {lst_std_rural:.4f} °C")
print(f"  Δ urbano-rural   : {delta_ur:.4f} °C")
print(f"  Threshold UHI    : {threshold:.4f} °C  "
      f"(mean_urban + {SIGMA_THRESHOLD}σ)")

# CSV urbano × rural
pd.DataFrame([{
    "lst_mean_urban_c":    round(lst_mean_urban, 4),
    "lst_std_urban_c":     round(lst_std_urban,  4),
    "lst_mean_rural_c":    round(lst_mean_rural,  4),
    "lst_std_rural_c":     round(lst_std_rural,   4),
    "lst_mean_sp_c":       round(lst_mean_sp,     4),
    "delta_urban_rural_c": round(delta_ur,        4),
    "threshold_c":         round(threshold,       4),
    "sigma_threshold":     SIGMA_THRESHOLD,
    "n_px_urban":          int(valid_urban.sum()),
    "n_px_rural":          int(valid_rural.sum()),
    "n_px_sp":             int(valid_sp.sum()),
    "n_px_water_sp":       int(n_water_sp),
    "mndwi_threshold":     MNDWI_THRESH,
}]).to_csv(OUT_DIR / "urban_rural_stats.csv", index=False)
print(f"  Salvo: urban_rural_stats.csv")

# Raster z-score (grid original, todos pixels SP)
print("\nCalculando raster z-score ...")
zscore_raster = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
zscore_raster[valid_sp] = (
    (lst_orig[valid_sp] - lst_mean_urban) / lst_std_urban
).astype("float32")


# =============================================================================
#%% 5) RECORTAR LST AO BUFFER SP
# =============================================================================

print("\nRecortando LST ao buffer SP ...")

boundary_buffer = boundary.copy()
boundary_buffer["geometry"] = boundary.geometry.buffer(BUFFER_M)
shapes_buffer   = [g.__geo_interface__ for g in boundary_buffer.geometry]

with rasterio.open(RASTER_FILES["LST"]) as src:
    lst_crop, crop_transform = rio_mask(
        src, shapes_buffer, crop=True, filled=True, nodata=np.nan
    )
    lst_crop = lst_crop[0].astype("float32")

crop_height, crop_width = lst_crop.shape
valid_crop = np.isfinite(lst_crop)

sp_mask_crop = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=(crop_height, crop_width),
    transform=crop_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)

print(f"  Grid recortado : {crop_height} × {crop_width} px")


# =============================================================================
#%% 6) SUAVIZAÇÃO GAUSSIAN
# =============================================================================

print(f"\nSuavizando LST (σ={SIGMA_SMOOTH} px) ...")

lst_fill = lst_crop.copy()
lst_fill[~valid_crop] = float(np.nanmin(lst_crop))
lst_smooth = gaussian_filter(lst_fill, sigma=SIGMA_SMOOTH)
lst_smooth[~valid_crop] = np.nan
lst_smooth_valid = lst_smooth.copy()
lst_smooth_valid[~valid_crop] = 0.0

lst_for_ws = lst_crop.copy()
lst_for_ws[~valid_crop] = np.nanmax(lst_crop) + 1.0


# =============================================================================
#%% 7) WATERSHED BRUTO (seeds em todo SP válido)
# =============================================================================

print("\nGerando watershed bruto (seeds em todo SP) ...")

coords_base = peak_local_max(
    lst_smooth_valid,
    min_distance   = MIN_DISTANCE_PX,
    labels         = (valid_crop & sp_mask_crop).astype(int),
    exclude_border = False,
)
markers_base = np.zeros((crop_height, crop_width), dtype="int32")
markers_base[coords_base[:, 0], coords_base[:, 1]] = \
    np.arange(1, len(coords_base) + 1)

labels_ws_base = watershed(
    -lst_for_ws, markers=markers_base,
    mask=valid_crop, connectivity=1,
)
labels_ws_base[~sp_mask_crop] = 0

print(f"  Seeds detectados : {len(coords_base):,}")
print(f"  Bacias em SP     : {int(labels_ws_base.max()):,}")


# =============================================================================
#%% 8) WATERSHED COM SEEDS QUENTES + THRESHOLD PIXEL A PIXEL
# =============================================================================

print(f"\nWatershed com seeds acima do threshold ({threshold:.3f} °C) ...")

hot_mask_seeds = (lst_smooth_valid >= threshold) & valid_crop
coords_hot     = peak_local_max(
    lst_smooth_valid,
    min_distance   = MIN_DISTANCE_PX,
    labels         = hot_mask_seeds.astype(int),
    exclude_border = False,
)
markers_hot = np.zeros((crop_height, crop_width), dtype="int32")
markers_hot[coords_hot[:, 0], coords_hot[:, 1]] = \
    np.arange(1, len(coords_hot) + 1)

labels_ws_hot = watershed(
    -lst_for_ws, markers=markers_hot,
    mask=valid_crop, connectivity=1,
)
labels_ws_hot[~sp_mask_crop] = 0

print(f"  Seeds quentes    : {len(coords_hot):,}")

# Threshold pixel a pixel — "nível do mar"
hot_pixels   = (lst_crop >= threshold) & sp_mask_crop & valid_crop

print("\nSegmentando ilhas pelas bacias ...")
labels_final = np.zeros((crop_height, crop_width), dtype="int32")
obj_id       = 1

for bacia_id in np.unique(labels_ws_hot):
    if bacia_id == 0:
        continue
    mask_b = (labels_ws_hot == bacia_id) & hot_pixels
    if mask_b.sum() == 0:
        continue
    sub_labels, n_sub = _label(mask_b, structure=STRUCT_4)
    for sub_id in range(1, n_sub + 1):
        labels_final[sub_labels == sub_id] = obj_id
        obj_id += 1

print(f"  Objetos antes do filtro de área : {obj_id - 1:,}")


# =============================================================================
#%% 9) FILTRO DE ÁREA MÍNIMA + ESTATÍSTICAS
# =============================================================================

print(f"\nFiltrando (mín {MIN_AREA_PX} px) e calculando estatísticas ...")

valid_oids, sizes, lst_means_obj = [], [], []

for oid in range(1, obj_id):
    mask_obj = labels_final == oid
    n_px     = int(mask_obj.sum())
    if n_px < MIN_AREA_PX:
        continue
    valid_oids.append(oid)
    sizes.append(n_px)
    lst_means_obj.append(float(lst_crop[mask_obj].mean()))

n_objects = len(valid_oids)
uhi_mask  = np.isin(labels_final, valid_oids)
px_uhi    = int(uhi_mask.sum())
area_arr  = np.array(sizes) * (pixel_m ** 2) / 1e6

print(f"\n  Ilhas UHI finais  : {n_objects:,}")
print(f"  Pixels UHI totais : {px_uhi:,}  "
      f"({px_uhi/valid_sp.sum()*100:.1f}% de SP  |  "
      f"{px_uhi/valid_urban.sum()*100:.1f}% zona urbana)")
print(f"  Área: média={area_arr.mean():.4f} km²  "
      f"máx={area_arr.max():.4f} km²  "
      f"mín={area_arr.min():.4f} km²")

pd.DataFrame({
    "obj_id":   valid_oids,
    "n_px":     sizes,
    "area_km2": [round(s * pixel_m**2 / 1e6, 4) for s in sizes],
    "lst_mean": [round(m, 3) for m in lst_means_obj],
}).to_csv(OUT_DIR / "uhi_stats.csv", index=False)
print(f"  Salvo: uhi_stats.csv")


# =============================================================================
#%% 10) EXPORTAR TIFs NO GRID ORIGINAL
# =============================================================================

# Todos os TIFs são exportados no grid original (2985 × 2684) para que
# as coordenadas (row, col) do shap_arrays.pkl sejam válidas diretamente.

print("\nProjetando no grid original e exportando TIFs ...")

# Calcular offset do recorte em relação ao grid original
col_off = round((crop_transform.c - orig_transform.c) / pixel_m)
row_off = round((orig_transform.f - crop_transform.f) / pixel_m)

def to_orig(crop_arr, fill=NODATA_OUT):
    """Insere o array recortado no grid original."""
    out = np.full((orig_height, orig_width), fill, dtype="float32")
    r0  = max(0, row_off)
    c0  = max(0, col_off)
    r1  = min(orig_height, row_off + crop_height)
    c1  = min(orig_width,  col_off + crop_width)
    out[r0:r1, c0:c1] = crop_arr[r0-row_off : r0-row_off+(r1-r0),
                                  c0-col_off : c0-col_off+(c1-c0)]
    return out

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

# TIF 1: IDs das ilhas
id_crop = np.full((crop_height, crop_width), NODATA_OUT, dtype="float32")
for oid in valid_oids:
    id_crop[labels_final == oid] = float(oid)
with rasterio.open(OUT_DIR / "uhi_ids.tif", "w", **out_meta) as dst:
    dst.write(to_orig(id_crop), 1)
print(f"  Salvo: uhi_ids.tif  (ID da ilha, nodata fora)")

# TIF 2: LST real por pixel (apenas dentro das ilhas UHI)
filt_crop = np.full((crop_height, crop_width), NODATA_OUT, dtype="float32")
for oid in valid_oids:
    mask_oid = labels_final == oid
    filt_crop[mask_oid] = lst_crop[mask_oid]
with rasterio.open(OUT_DIR / "uhi_filtered.tif", "w", **out_meta) as dst:
    dst.write(to_orig(filt_crop), 1)
print(f"  Salvo: uhi_filtered.tif  (LST real por pixel, nodata fora das ilhas)")

# TIF 3: Bacias brutas
raw_crop = np.full((crop_height, crop_width), NODATA_OUT, dtype="float32")
raw_crop[labels_ws_base > 0] = labels_ws_base[labels_ws_base > 0].astype("float32")
with rasterio.open(OUT_DIR / "uhi_watershed_raw.tif", "w", **out_meta) as dst:
    dst.write(to_orig(raw_crop), 1)
print(f"  Salvo: uhi_watershed_raw.tif  (bacias brutas)")

# TIF 4: Z-score (já calculado no grid original)
with rasterio.open(OUT_DIR / "uhi_zscore.tif", "w", **out_meta) as dst:
    dst.write(zscore_raster, 1)
print(f"  Salvo: uhi_zscore.tif  (z-score = (LST - mean_urban) / std_urban)")


# =============================================================================
#%% 11) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 07_uhi_watershed.py")
print("="*65)
print(f"\n  Referência : Zona Urbana sem água (MNDWI>{MNDWI_THRESH})")
print(f"  LST média urbana  : {lst_mean_urban:.4f} °C")
print(f"  LST std urbana    : {lst_std_urban:.4f} °C")
print(f"  LST média rural   : {lst_mean_rural:.4f} °C")
print(f"  Δ urbano-rural    : {delta_ur:.4f} °C")
print(f"  Threshold         : {threshold:.4f} °C  "
      f"(mean + {SIGMA_THRESHOLD}σ)")
print(f"\n  Ilhas UHI         : {n_objects:,}")
print(f"  Cobertura SP      : {px_uhi/valid_sp.sum()*100:.1f}%")
print(f"  Cobertura urbana  : {px_uhi/valid_urban.sum()*100:.1f}%")
print(f"  Área média        : {area_arr.mean():.4f} km²")
print(f"  Área máxima       : {area_arr.max():.4f} km²")
print(f"\n  Exportados em     : {OUT_DIR}")
print(f"    urban_rural_stats.csv")
print(f"    uhi_stats.csv")
print(f"    uhi_ids.tif")
print(f"    uhi_filtered.tif")
print(f"    uhi_watershed_raw.tif")
print(f"    uhi_zscore.tif")
print(f"\n  Próximo passo → 08_shap_by_object.py")
print("="*65 + "\n")
