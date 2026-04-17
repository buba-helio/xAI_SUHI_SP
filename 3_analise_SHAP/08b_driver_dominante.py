# -*- coding: utf-8 -*-
"""
08b_driver_dominante.py — TCC UHI São Paulo
=============================================
Classifica cada pixel UHI e cada ilha de calor pelo seu driver
dominante — a feature com maior |SHAP| médio. Script independente:
recalcula SHAP do zero a partir do modelo RF e dos rasters, sem
depender de nenhuma saída do script 08.

Pipeline:
  1) Carregar modelo RF (Actionable_11) e produtos do script 07
  2) Extrair features para pixels UHI
  3) Calcular SHAP em batches
  4) Remover NDMI (redundante com NDBI, r=0.958)
  5) Classificar pixels pelo driver dominante (argmax |SHAP|)
  6) Agregar por ilha → driver dominante da ilha (argmax |mean SHAP|)
  7) Reportar proporções no console
  8) Exportar TIFs, CSVs e gráficos

Saídas → outputs/3_analise_SHAP/08b_driver_dominante/
  driver_pixels.tif          — raster com ID do driver dominante
  driver_islands.tif         — raster com ID do driver dominante por ilha
  driver_stats_pixels.csv    — proporção por driver (escala pixel)
  driver_stats_islands.csv   — proporção por driver (escala ilha)
  mapa_driver_pixels.png
  mapa_driver_islands.png
  barras_driver_pixels.png
  barras_driver_islands.png

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""

import sys
import gc
import time
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rasterio
import shap

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08b — DRIVER DOMINANTE UHI — TCC UHI São Paulo")
print("="*65)

np.random.seed(SEED)


# =============================================================================
#%% 1) PARÂMETROS
# =============================================================================

MODEL_NAME        = "Actionable_11"
BATCH_SIZE        = 5_000
N_ESTIMATORS_SHAP = 200
FEATURE_DROP      = ["NDMI"]
NODATA_OUT        = -9999.0

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08b_driver_dominante"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta de cores — uma por feature (máx 11)
DRIVER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8"
]

print(f"\n  Modelo     : {MODEL_NAME}")
print(f"  Batch size : {BATCH_SIZE:,}")
print(f"  Drop       : {FEATURE_DROP}")
print(f"  Saída      : {OUT_DIR}")


# =============================================================================
#%% 2) CARREGAR MODELO RF
# =============================================================================

print(f"\nCarregando modelo RF ({MODEL_NAME}) ...")
t0 = time.time()

with open(RF_DIR / MODEL_NAME / "rf_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open(RF_DIR / MODEL_NAME / "pixel_arrays.pkl", "rb") as f:
    pa = pickle.load(f)
feature_names_all = pa["feature_names"]
del pa; gc.collect()

rf_model.estimators_ = rf_model.estimators_[:N_ESTIMATORS_SHAP]
rf_model.n_estimators = N_ESTIMATORS_SHAP

print(f"  Carregado em       : {time.time()-t0:.1f}s")
print(f"  Estimadores (SHAP) : {rf_model.n_estimators}")
print(f"  Features (modelo)  : {len(feature_names_all)}")


# =============================================================================
#%% 3) CARREGAR PRODUTOS DO SCRIPT 07
# =============================================================================

print("\nCarregando produtos do script 07 ...")

with rasterio.open(SHAP_DIR / "uhi_ids.tif") as src:
    uhi_ids_raster = src.read(1).astype("float32")
    orig_transform = src.transform
    orig_crs       = src.crs
    orig_height    = src.height
    orig_width     = src.width
    orig_meta      = src.meta.copy()

uhi_pixel_mask     = np.isfinite(uhi_ids_raster) & (uhi_ids_raster > 0)
uhi_rows, uhi_cols = np.where(uhi_pixel_mask)
uhi_obj_ids        = uhi_ids_raster[uhi_pixel_mask].astype(int)
n_uhi_pixels       = len(uhi_rows)

stats_07   = pd.read_csv(SHAP_DIR / "uhi_stats.csv")
island_ids = stats_07["obj_id"].values
n_islands  = len(island_ids)

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != orig_crs:
    boundary = boundary.to_crs(orig_crs)

print(f"  Pixels UHI : {n_uhi_pixels:,}")
print(f"  Ilhas UHI  : {n_islands:,}")
print(f"  Grid       : {orig_height} × {orig_width} px")


# =============================================================================
#%% 4) EXTRAIR FEATURES PARA PIXELS UHI
# =============================================================================

print("\nExtraindo features ...")

n_feat_all = len(feature_names_all)
X_uhi      = np.zeros((n_uhi_pixels, n_feat_all), dtype="float32")

for fi, feat in enumerate(feature_names_all):
    with rasterio.open(RASTER_FILES[feat]) as src:
        raster = src.read(1).astype("float32")
    X_uhi[:, fi] = raster[uhi_rows, uhi_cols]
    del raster; gc.collect()
    print(f"  [{fi+1:2d}/{n_feat_all}] {feat}")

nan_mask = ~np.isfinite(X_uhi).all(axis=1)
if nan_mask.sum() > 0:
    valid = ~nan_mask
    X_uhi       = X_uhi[valid]
    uhi_rows    = uhi_rows[valid]
    uhi_cols    = uhi_cols[valid]
    uhi_obj_ids = uhi_obj_ids[valid]
    n_uhi_pixels = len(uhi_rows)
    print(f"  {nan_mask.sum():,} pixels com NaN excluídos → {n_uhi_pixels:,} restantes")


# =============================================================================
#%% 5) CALCULAR SHAP EM BATCHES
# =============================================================================

print(f"\nCriando TreeExplainer ...")
t0 = time.time()
explainer  = shap.TreeExplainer(rf_model)
base_value = float(np.array(explainer.expected_value).ravel()[0])
print(f"  TreeExplainer criado em {time.time()-t0:.1f}s")
print(f"  Base value : {base_value:.4f} °C")

del rf_model; gc.collect()

n_batches       = int(np.ceil(n_uhi_pixels / BATCH_SIZE))
shap_vals_all   = np.zeros((n_uhi_pixels, n_feat_all), dtype="float32")
times_per_batch = []

print(f"\nCalculando SHAP ({n_batches} batches de {BATCH_SIZE:,} pixels) ...")

for i in range(n_batches):
    t_batch = time.time()
    start   = i * BATCH_SIZE
    end     = min(start + BATCH_SIZE, n_uhi_pixels)
    sv      = explainer.shap_values(
        X_uhi[start:end], approximate=True, check_additivity=False)
    shap_vals_all[start:end] = sv.astype("float32")
    elapsed = time.time() - t_batch
    times_per_batch.append(elapsed)
    remaining = (n_batches - i - 1) * np.mean(times_per_batch)
    print(f"  Batch {i+1:3d}/{n_batches}  "
          f"({(i+1)/n_batches*100:5.1f}%)  "
          f"{elapsed:5.1f}s  "
          f"restante ≈ {remaining/60:.1f} min")
    del sv; gc.collect()

print(f"\n  SHAP concluído — {n_uhi_pixels:,} pixels  "
      f"({sum(times_per_batch)/60:.1f} min)")


# =============================================================================
#%% 6) REMOVER NDMI
# =============================================================================

drop_idx     = [feature_names_all.index(f) for f in FEATURE_DROP
                if f in feature_names_all]
keep_idx     = [i for i in range(n_feat_all) if i not in drop_idx]
feature_names = [feature_names_all[i] for i in keep_idx]
labels_short  = [LABELS_PT_SHORT.get(f, f) for f in feature_names]
n_features    = len(feature_names)
shap_vals     = shap_vals_all[:, keep_idx]

print(f"\nFeatures após remoção de {FEATURE_DROP}: {n_features}")
print(f"  {feature_names}")


# =============================================================================
#%% 7) DRIVER DOMINANTE — PIXELS
# =============================================================================

print("\n" + "="*65)
print("DRIVER DOMINANTE — ESCALA DE PIXEL")
print("="*65)

# Para cada pixel: índice da feature com maior |SHAP|
driver_px_idx  = np.argmax(np.abs(shap_vals), axis=1)  # (n_pixels,)
driver_px_shap = np.array([
    shap_vals[i, driver_px_idx[i]] for i in range(n_uhi_pixels)
])  # valor SHAP do driver (com sinal)

# Proporção por driver
px_counts = pd.Series(driver_px_idx).value_counts().sort_index()

print(f"\n  {'Feature':<25} {'N pixels':>10}  {'%':>7}  {'SHAP médio':>12}")
print("  " + "-"*58)
rows_px = []
for fi in range(n_features):
    n_fi   = int((driver_px_idx == fi).sum())
    pct    = n_fi / n_uhi_pixels * 100
    mask   = driver_px_idx == fi
    shap_m = float(driver_px_shap[mask].mean()) if n_fi > 0 else 0.0
    print(f"  {labels_short[fi]:<25} {n_fi:>10,}  {pct:>6.1f}%  {shap_m:>+12.4f}")
    rows_px.append({
        "feature":        feature_names[fi],
        "label":          labels_short[fi],
        "n_pixels":       n_fi,
        "pct_pixels":     round(pct, 2),
        "shap_mean":      round(shap_m, 4),
    })

df_px = pd.DataFrame(rows_px).sort_values("n_pixels", ascending=False)
df_px.to_csv(OUT_DIR / "driver_stats_pixels.csv", index=False)
print(f"\n  Salvo: driver_stats_pixels.csv")


# =============================================================================
#%% 8) DRIVER DOMINANTE — ILHAS
# =============================================================================

print("\n" + "="*65)
print("DRIVER DOMINANTE — ESCALA DE ILHA")
print("="*65)

# Para cada ilha: média dos |SHAP| dos seus pixels → driver = argmax
id_to_idx      = {int(oid): i for i, oid in enumerate(island_ids)}
shap_isl_mean  = np.zeros((n_islands, n_features), dtype="float32")

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_isl_mean[idx] = shap_vals[mask_isl].mean(axis=0)

# Driver dominante por ilha
driver_isl_idx  = np.argmax(np.abs(shap_isl_mean), axis=1)  # (n_islands,)
driver_isl_shap = np.array([
    shap_isl_mean[i, driver_isl_idx[i]] for i in range(n_islands)
])

print(f"\n  {'Feature':<25} {'N ilhas':>9}  {'%':>7}  "
      f"{'SHAP médio':>12}  {'Área média km²':>15}  {'LST média':>10}")
print("  " + "-"*80)
rows_isl = []
for fi in range(n_features):
    n_fi  = int((driver_isl_idx == fi).sum())
    pct   = n_fi / n_islands * 100
    mask  = driver_isl_idx == fi
    shap_m = float(driver_isl_shap[mask].mean()) if n_fi > 0 else 0.0
    # Descritores morfológicos das ilhas desse driver
    isl_in = island_ids[mask]
    sub    = stats_07[stats_07["obj_id"].isin(isl_in)]
    area_m = float(sub["area_km2"].mean()) if len(sub) > 0 else 0.0
    lst_m  = float(sub["lst_mean"].mean()) if len(sub) > 0 else 0.0
    print(f"  {labels_short[fi]:<25} {n_fi:>9,}  {pct:>6.1f}%  "
          f"{shap_m:>+12.4f}  {area_m:>15.4f}  {lst_m:>10.3f}")
    rows_isl.append({
        "feature":        feature_names[fi],
        "label":          labels_short[fi],
        "n_islands":      n_fi,
        "pct_islands":    round(pct, 2),
        "shap_mean":      round(shap_m, 4),
        "area_km2_mean":  round(area_m, 4),
        "lst_mean_c":     round(lst_m, 3),
    })

df_isl = pd.DataFrame(rows_isl).sort_values("n_islands", ascending=False)
df_isl.to_csv(OUT_DIR / "driver_stats_islands.csv", index=False)
print(f"\n  Salvo: driver_stats_islands.csv")


# =============================================================================
#%% 9) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

# TIF pixels — valor = índice do driver + 1
drv_px_raster = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
drv_px_raster[uhi_rows, uhi_cols] = (driver_px_idx + 1).astype("float32")
with rasterio.open(OUT_DIR / "driver_pixels.tif", "w", **out_meta) as dst:
    dst.write(drv_px_raster, 1)
del drv_px_raster; gc.collect()
print("  Salvo: driver_pixels.tif")

# TIF ilhas — cada pixel da ilha recebe o índice do driver da ilha
drv_isl_map    = dict(zip(island_ids.tolist(),
                          (driver_isl_idx + 1).tolist()))
drv_isl_raster = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, drv in drv_isl_map.items():
    drv_isl_raster[uhi_ids_raster == oid] = float(drv)
with rasterio.open(OUT_DIR / "driver_islands.tif", "w", **out_meta) as dst:
    dst.write(drv_isl_raster, 1)
del drv_isl_raster; gc.collect()
print("  Salvo: driver_islands.tif")


# =============================================================================
#%% 10) GRÁFICOS DE BARRAS — proporção por driver
# =============================================================================

print("\nGerando gráficos de barras ...")

def plot_driver_barras(df, n_col, pct_col, title, path):
    df_s = df.sort_values(pct_col, ascending=True)
    fig, ax = plt.subplots(
        figsize=(7, max(3.5, 0.42 * len(df_s))),
        constrained_layout=True)
    colors = [DRIVER_COLORS[feature_names.index(f)]
              for f in df_s["feature"]]
    bars = ax.barh(df_s["label"], df_s[pct_col],
                   color=colors, alpha=0.85, edgecolor="white",
                   linewidth=0.5)
    # Rótulo com n e % dentro/fora da barra
    for bar, (_, row) in zip(bars, df_s.iterrows()):
        w   = bar.get_width()
        n   = int(row[n_col])
        txt = f"  {n:,}  ({w:.1f}%)"
        ax.text(w + 0.3, bar.get_y() + bar.get_height()/2,
                txt, va="center", fontsize=8)
    ax.set_xlabel("% do total", fontsize=9)
    ax.set_xlim(0, df_s[pct_col].max() * 1.28)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

plot_driver_barras(
    df_px, "n_pixels", "pct_pixels",
    f"Driver dominante — escala de pixel  (n={n_uhi_pixels:,})",
    OUT_DIR / "barras_driver_pixels.png")
plot_driver_barras(
    df_isl, "n_islands", "pct_islands",
    f"Driver dominante — escala de ilha  (n={n_islands:,})",
    OUT_DIR / "barras_driver_islands.png")
print("  Salvos: barras_driver_pixels/islands.png")


# =============================================================================
#%% 11) MAPAS — pixels e ilhas coloridos pelo driver dominante
# =============================================================================

print("\nGerando mapas ...")

def plot_driver_map(tif_path, df_stats, pct_col, title, path):
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype("float32")

    # Quais drivers realmente aparecem neste TIF
    present = sorted([int(v) for v in np.unique(arr)
                      if v != NODATA_OUT and not np.isnan(v)])

    img = np.zeros((*arr.shape, 4), dtype="float32")
    patches = []
    for drv_id in present:
        fi   = drv_id - 1
        rgba = plt.matplotlib.colors.to_rgba(DRIVER_COLORS[fi % len(DRIVER_COLORS)])
        mask = arr == drv_id
        for ch, val in enumerate(rgba[:3]):
            img[:, :, ch][mask] = val
        img[:, :, 3][mask] = 0.85

        # Rótulo da legenda com %
        row  = df_stats[df_stats["feature"] == feature_names[fi]]
        pct  = float(row[pct_col].iloc[0]) if len(row) > 0 else 0.0
        lbl  = f"{labels_short[fi]}  ({pct:.1f}%)"
        patches.append(mpatches.Patch(
            color=DRIVER_COLORS[fi % len(DRIVER_COLORS)], label=lbl))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(img, aspect="equal", interpolation="nearest")
    boundary.boundary.plot(ax=ax, edgecolor="black",
                           linewidth=0.8, zorder=5, aspect=None)
    ax.legend(handles=patches, fontsize=7.5,
              loc="lower right", framealpha=0.9,
              title="Driver dominante", title_fontsize=8)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.show(); plt.close()

plot_driver_map(
    OUT_DIR / "driver_pixels.tif", df_px, "pct_pixels",
    "Driver dominante — escala de pixel",
    OUT_DIR / "mapa_driver_pixels.png")
plot_driver_map(
    OUT_DIR / "driver_islands.tif", df_isl, "pct_islands",
    "Driver dominante — escala de ilha",
    OUT_DIR / "mapa_driver_islands.png")
print("  Salvos: mapa_driver_pixels/islands.png")


# =============================================================================
#%% 12) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08b_driver_dominante.py")
print("="*65)
print(f"\n  Modelo       : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features     : {n_features}  (NDMI excluído)")
print(f"  Pixels UHI   : {n_uhi_pixels:,}")
print(f"  Ilhas UHI    : {n_islands:,}")

print(f"\n  TOP 3 drivers — pixel:")
for _, row in df_px.head(3).iterrows():
    print(f"    {row['label']:<25} {row['pct_pixels']:>5.1f}%")

print(f"\n  TOP 3 drivers — ilha:")
for _, row in df_isl.head(3).iterrows():
    print(f"    {row['label']:<25} {row['pct_islands']:>5.1f}%")

print(f"\n  Exportados em : {OUT_DIR}")
print(f"    driver_stats_pixels.csv  /  driver_stats_islands.csv")
print(f"    driver_pixels.tif        /  driver_islands.tif")
print(f"    barras_driver_pixels.png /  barras_driver_islands.png")
print(f"    mapa_driver_pixels.png   /  mapa_driver_islands.png")
print("="*65 + "\n")
