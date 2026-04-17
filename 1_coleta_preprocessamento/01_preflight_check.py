# -*- coding: utf-8 -*-
"""
01a_preflight_check.py — TCC UHI São Paulo
==========================================
Verifica existência, alinhamento e estatísticas básicas de todos os
rasters de entrada. Roda em segundos — sem gráficos, sem memória pesada.

Execute este script sempre que:
  - configurar o projeto em uma nova máquina
  - adicionar ou substituir um arquivo raster
  - alterar caminhos no config.py

Saída: apenas console — nenhum arquivo gravado.
Visualização EDA (thumbnail + boxplot) → 01b_eda_boxplots.py

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""

import sys
from pathlib import Path

# ── Allow imports from project root ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
import geopandas as gpd
from config import (
    RASTER_FILES, TARGET, BOUNDARY_PATH, OUTPUT_DIR, RESAMPLING_METHODS
)

#%% 1) Load reference grid from LST raster

print("\n" + "="*65)
print("PRE-FLIGHT CHECK — TCC UHI São Paulo")
print("="*65)

lst_path = RASTER_FILES[TARGET]
print(f"\nRaster de referência (LST): {lst_path.name}")

if not lst_path.exists():
    print("  ✗ Arquivo LST não encontrado — abortando.")
    sys.exit(1)

with rasterio.open(lst_path) as ref:
    ref_crs       = ref.crs
    ref_transform = ref.transform
    ref_shape     = (ref.height, ref.width)
    ref_res       = (ref.res[0], ref.res[1])
    ref_nodata    = ref.nodata

print(f"  CRS        : {ref_crs}")
print(f"  Shape      : {ref_shape[0]} linhas × {ref_shape[1]} cols")
print(f"  Resolução  : {ref_res[0]:.2f} × {ref_res[1]:.2f} m")
print(f"  NoData     : {ref_nodata}")

#%% 2) Check all rasters + basic statistics

print("\n" + "-"*90)
print(f"  {'Feature':<22} {'Status':<18} {'Res(m)':^7}  "
      f"{'Min':>9} {'Max':>9} {'NaN count':>11} {'Nodata val':>12}")
print("-"*90)

all_ok = True
issues = []

for name, path in RASTER_FILES.items():

    if not path.exists():
        print(f"  {name:<22} ✗ ARQUIVO NÃO ENCONTRADO: {path.name}")
        all_ok = False
        issues.append(f"{name}: arquivo não encontrado")
        continue

    try:
        with rasterio.open(path) as src:
            crs_ok        = src.crs == ref_crs
            transform_ok  = src.transform == ref_transform
            shape_ok      = (src.height, src.width) == ref_shape
            aligned       = crs_ok and transform_ok and shape_ok
            will_resample = name in RESAMPLING_METHODS

            if not crs_ok:
                status = "✗ CRS DIVERGENTE"
                all_ok = False
                issues.append(f"{name}: CRS {src.crs} ≠ {ref_crs}")
            elif not aligned and not will_resample:
                status = "⚠ add to RESAMPLING?"
                all_ok = False
                issues.append(f"{name}: não alinhado e não está em RESAMPLING_METHODS")
            elif aligned:
                status = "✓ alinhado"
            else:
                status = "~ será reamostrado"

            arr   = src.read(1).astype("float32")
            nd    = src.nodata
            n_nan = int(np.isnan(arr).sum())
            v_min = float(np.nanmin(arr)) if not np.all(np.isnan(arr)) else float("nan")
            v_max = float(np.nanmax(arr)) if not np.all(np.isnan(arr)) else float("nan")

            print(f"  {name:<22} {status:<18} {src.res[0]:^7.1f}  "
                  f"{v_min:>9.3f} {v_max:>9.3f} {n_nan:>11,} {str(nd):>12}")

    except Exception as e:
        print(f"  {name:<22} ✗ ERRO AO ABRIR: {e}")
        all_ok = False
        issues.append(f"{name}: {e}")

print("-"*90)

#%% 3) Check boundary shapefile

print("\nShapefile de limite municipal:")
if not BOUNDARY_PATH.exists():
    print(f"  ✗ NÃO ENCONTRADO: {BOUNDARY_PATH}")
    all_ok = False
    issues.append("shapefile de limite não encontrado")
else:
    try:
        boundary  = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
        crs_match = boundary.crs == ref_crs
        print(f"  ✓ Encontrado  |  {len(boundary)} feição(ões)  "
              f"|  CRS compatível: {'✓' if crs_match else '✗ — será reprojetado'}")
        if not crs_match:
            print(f"    CRS boundary : {boundary.crs}")
            print(f"    CRS raster   : {ref_crs}")
    except Exception as e:
        print(f"  ✗ Erro ao ler: {e}")
        all_ok = False
        issues.append(f"boundary: {e}")


#%% 4) Check / create outputs folder

print("\nPasta de saída:")
if not OUTPUT_DIR.exists():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  Criada: {OUTPUT_DIR}")
else:
    print(f"  ✓ existe: {OUTPUT_DIR}")

#%% 5) Final verdict

print("\n" + "="*65)
if all_ok:
    print("✓ Todas as verificações passaram.")
    print("  Próximo passo: 02_boxplots.py")
    print("  Ou diretamente: 03_CVblocs_TrainTestSplot.py")
else:
    print("✗ Problemas encontrados — corrija antes de rodar o pipeline:")
    for issue in issues:
        print(f"  → {issue}")
print("="*65 + "\n")
