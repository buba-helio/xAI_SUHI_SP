# -*- coding: utf-8 -*-
"""
08_shap_by_object.py — TCC UHI São Paulo
==========================================
Cálculo de SHAP para todos os pixels de Ilhas de Calor Urbanas (UHI)
e classificação por tipologia via K-Means, em duas escalas:
  - Pixel a pixel (desagregado)
  - Por ilha (perfil SHAP médio por objeto UHI)

O SHAP é calculado do zero para todos os pixels UHI usando o modelo
RF treinado (Actionable_11). O modelo pode ser aplicado a qualquer
pixel — inclusive os que estavam nos blocos de holdout do script 05.

Pipeline:
  1)  Carregar modelo RF (Actionable_11) e produtos do script 07
  2)  Extrair os 11 valores de feature para cada pixel UHI
  3)  Calcular SHAP em batches (approximate=True, 500 estimadores)
      com estimativa de tempo em tempo real
  4)  Salvar array SHAP pixel a pixel → shap_uhi_pixels.pkl
  5)  Agregar SHAP por ilha → perfil médio por objeto
  6)  Salvar agregado por ilha → shap_uhi_islands.pkl
  7)  K-Means + silhouette automático — escala de pixel
  8)  K-Means + silhouette automático — escala de ilha
  9)  Exportar TIFs de cluster (grid original)
  10) Exportar CSVs de estatísticas por cluster
  11) Exportar gráficos: radar SHAP, barras SHAP, mapa de centroides

Saídas → outputs/3_analise_SHAP/08_tipologias/
  shap_uhi_pixels.pkl
  shap_uhi_islands.pkl
  uhi_cluster_pixels.tif
  uhi_cluster_islands.tif
  cluster_stats_pixels.csv
  cluster_stats_islands.csv
  radar_shap_pixels.png  /  radar_shap_islands.png
  barras_shap_pixels.png /  barras_shap_islands.png
  mapa_clusters_islands.png

Pré-requisitos:
  outputs/2_modelo_random_forest/Actionable_11/rf_model.pkl
  outputs/3_analise_SHAP/uhi_ids.tif
  outputs/3_analise_SHAP/uhi_stats.csv
  config.py com RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
             SEED, LABELS_PT_SHORT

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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import shap

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08 — SHAP POR OBJETO UHI — TCC UHI São Paulo")
print("="*65)

np.random.seed(SEED)
rng = np.random.default_rng(SEED)


# =============================================================================
#%% 1) PARÂMETROS
# =============================================================================

MODEL_NAME  = "Actionable_11"
BATCH_SIZE  = 1_000       # pixels por batch SHAP (conservador para RAM)
K_RANGE     = range(2, 9) # K testados no silhouette
NODATA_OUT  = -9999.0

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08_tipologias"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo       : {MODEL_NAME}")
print(f"  Batch size   : {BATCH_SIZE:,} pixels")
print(f"  K testados   : {list(K_RANGE)}")
print(f"  Saída        : {OUT_DIR}")


# =============================================================================
#%% 2) CARREGAR MODELO RF
# =============================================================================

print(f"\nCarregando modelo RF ({MODEL_NAME}) ...")
t0 = time.time()

with open(RF_DIR / MODEL_NAME / "rf_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

# feature_names_in_ só existe no scikit-learn >= 1.0
# Carregar do pixel_arrays.pkl que registra as features de cada modelo
with open(RF_DIR / MODEL_NAME / "pixel_arrays.pkl", "rb") as f:
    pa = pickle.load(f)
feature_names = pa["feature_names"]
del pa
gc.collect()

n_features   = len(feature_names)
labels_short = [LABELS_PT_SHORT.get(f, f) for f in feature_names]

# Reduzir para 200 estimadores para caber na RAM (de ~6 GB → ~2.5 GB).
# approximate=True com 200 árvores produz SHAP estável para este n de pixels.
# Nota: para rodar com os 500 estimadores originais é necessário ≥ 20 GB de RAM.
N_ESTIMATORS_SHAP = 200
rf_model.estimators_ = rf_model.estimators_[:N_ESTIMATORS_SHAP]
rf_model.n_estimators = N_ESTIMATORS_SHAP

print(f"  Carregado em        : {time.time()-t0:.1f}s")
print(f"  Estimadores (SHAP)  : {rf_model.n_estimators}  "
      f"(reduzido de 500 para economizar RAM)")
print(f"  N features          : {n_features}")
print(f"  Features            : {feature_names}")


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

# Todos os pixels UHI — ID > 0 e finito
uhi_pixel_mask = np.isfinite(uhi_ids_raster) & (uhi_ids_raster > 0)
uhi_rows, uhi_cols = np.where(uhi_pixel_mask)
uhi_obj_ids    = uhi_ids_raster[uhi_pixel_mask].astype(int)
n_uhi_pixels   = len(uhi_rows)

stats_07 = pd.read_csv(SHAP_DIR / "uhi_stats.csv")
island_ids = stats_07["obj_id"].values
n_islands  = len(island_ids)

boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != orig_crs:
    boundary = boundary.to_crs(orig_crs)
pixel_m = abs(orig_transform.a)

print(f"  Pixels UHI  : {n_uhi_pixels:,}")
print(f"  Ilhas UHI   : {n_islands:,}")
print(f"  Grid        : {orig_height} × {orig_width} px")


# =============================================================================
#%% 4) EXTRAIR FEATURES PARA PIXELS UHI
# =============================================================================

print("\nExtraindo features para pixels UHI ...")

X_uhi = np.zeros((n_uhi_pixels, n_features), dtype="float32")

for fi, feat in enumerate(feature_names):
    with rasterio.open(RASTER_FILES[feat]) as src:
        raster = src.read(1).astype("float32")
    X_uhi[:, fi] = raster[uhi_rows, uhi_cols]
    del raster
    gc.collect()
    print(f"  [{fi+1:2d}/{n_features}] {feat}")

# Verificar NaN
nan_mask = ~np.isfinite(X_uhi).all(axis=1)
n_nan    = int(nan_mask.sum())
if n_nan > 0:
    print(f"\n  Atenção: {n_nan:,} pixels com NaN — excluídos")
    valid_mask  = ~nan_mask
    X_uhi       = X_uhi[valid_mask]
    uhi_rows    = uhi_rows[valid_mask]
    uhi_cols    = uhi_cols[valid_mask]
    uhi_obj_ids = uhi_obj_ids[valid_mask]
    n_uhi_pixels = len(uhi_rows)
    print(f"  Pixels restantes: {n_uhi_pixels:,}")

print(f"\n  X_uhi shape : {X_uhi.shape}")


# =============================================================================
#%% 5) CALCULAR SHAP EM BATCHES
# =============================================================================

print(f"\nCriando TreeExplainer ...")
t0 = time.time()
explainer  = shap.TreeExplainer(rf_model)
base_value = float(explainer.expected_value)
print(f"  TreeExplainer criado em {time.time()-t0:.1f}s")
print(f"  Base value : {base_value:.4f} °C")

# Liberar modelo da RAM imediatamente — ~6 GB liberados antes dos batches
del rf_model
gc.collect()

n_batches = int(np.ceil(n_uhi_pixels / BATCH_SIZE))
print(f"\nCalculando SHAP ({n_batches} batches de {BATCH_SIZE:,} pixels) ...")

shap_vals       = np.zeros((n_uhi_pixels, n_features), dtype="float32")
times_per_batch = []

for i in range(n_batches):
    t_batch = time.time()
    start   = i * BATCH_SIZE
    end     = min(start + BATCH_SIZE, n_uhi_pixels)

    sv = explainer.shap_values(
        X_uhi[start:end],
        approximate=True,
        check_additivity=False,
    )
    shap_vals[start:end] = sv.astype("float32")

    elapsed   = time.time() - t_batch
    times_per_batch.append(elapsed)
    avg_t     = np.mean(times_per_batch)
    remaining = (n_batches - i - 1) * avg_t
    pct       = (i + 1) / n_batches * 100

    print(f"  Batch {i+1:4d}/{n_batches}  "
          f"({pct:5.1f}%)  "
          f"{elapsed:5.1f}s/batch  "
          f"restante ≈ {remaining/60:.1f} min")

    del sv
    gc.collect()

print(f"\n  SHAP concluído — {n_uhi_pixels:,} pixels")
print(f"  Tempo total    : {sum(times_per_batch)/60:.1f} min")


# =============================================================================
#%% 6) SALVAR SHAP PIXEL A PIXEL
# =============================================================================

print("\nSalvando SHAP pixel a pixel ...")

shap_pixels_data = {
    "shap_vals":     shap_vals,      # (n_pixels, n_features)
    "X_uhi":         X_uhi,          # features de cada pixel
    "rows":          uhi_rows,       # row no grid original
    "cols":          uhi_cols,       # col no grid original
    "obj_ids":       uhi_obj_ids,    # ID da ilha de cada pixel
    "feature_names": feature_names,
    "base_value":    base_value,
    "model":         MODEL_NAME,
}

path_px_pkl = OUT_DIR / "shap_uhi_pixels.pkl"
with open(path_px_pkl, "wb") as f:
    pickle.dump(shap_pixels_data, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"  Salvo: {path_px_pkl.name}  ({shap_vals.nbytes/1e6:.1f} MB)")


# =============================================================================
#%% 7) AGREGAR SHAP POR ILHA
# =============================================================================

print("\nAgregando SHAP por ilha ...")

id_to_idx    = {int(oid): i for i, oid in enumerate(island_ids)}
shap_islands = np.zeros((n_islands, n_features), dtype="float32")
lst_var      = np.zeros(n_islands, dtype="float32")  # heterogeneidade interna

lst_fi = feature_names.index("LST") if "LST" in feature_names else None

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_islands[idx] = shap_vals[mask_isl].mean(axis=0)
    if lst_fi is not None:
        lst_var[idx] = float(X_uhi[mask_isl, lst_fi].var())

print(f"  Perfis agregados para {n_islands:,} ilhas")

# Salvar agregado por ilha
shap_islands_data = {
    "shap_islands":  shap_islands,   # (n_islands, n_features)
    "island_ids":    island_ids,
    "lst_var":       lst_var,        # variância LST interna (descritor)
    "feature_names": feature_names,
    "base_value":    base_value,
    "model":         MODEL_NAME,
    "stats_07":      stats_07,
}

path_isl_pkl = OUT_DIR / "shap_uhi_islands.pkl"
with open(path_isl_pkl, "wb") as f:
    pickle.dump(shap_islands_data, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"  Salvo: {path_isl_pkl.name}")


# =============================================================================
#%% 8) K-MEANS — FUNÇÃO AUXILIAR
# =============================================================================

def run_kmeans(profiles, label_str):
    """Normaliza, roda K-Means para K em K_RANGE, retorna melhor K e labels."""
    print(f"\n  K-Means [{label_str}] — {len(profiles):,} observações")

    scaler      = StandardScaler()
    prof_norm   = scaler.fit_transform(profiles)
    k_vals      = list(K_RANGE)
    silhouettes = []
    n_sil       = min(20_000, len(profiles))

    for k in k_vals:
        t0  = time.time()
        km  = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        lbl = km.fit_predict(prof_norm)
        if len(profiles) > n_sil:
            idx_sil = rng.choice(len(profiles), n_sil, replace=False)
            sil = float(silhouette_score(
                prof_norm[idx_sil], lbl[idx_sil], random_state=SEED))
        else:
            sil = float(silhouette_score(prof_norm, lbl, random_state=SEED))
        silhouettes.append(sil)
        print(f"    K={k}  silhouette={sil:.4f}  ({time.time()-t0:.1f}s)")

    best_k_idx = int(np.argmax(silhouettes))
    best_k     = k_vals[best_k_idx]
    best_sil   = silhouettes[best_k_idx]
    print(f"  → Melhor K={best_k}  (silhouette={best_sil:.4f})")

    km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    labels   = km_final.fit_predict(prof_norm)

    pca    = PCA(n_components=2, random_state=SEED)
    emb_2d = pca.fit_transform(prof_norm)

    return {
        "labels":      labels,
        "k":           best_k,
        "best_sil":    best_sil,
        "silhouettes": silhouettes,
        "k_vals":      k_vals,
        "emb_2d":      emb_2d,
        "prof_norm":   prof_norm,
    }


# =============================================================================
#%% 9) K-MEANS PIXEL A PIXEL
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — ESCALA DE PIXEL")
print("="*65)

km_px = run_kmeans(shap_vals, "pixel")
k_px  = km_px["k"]

for c in range(k_px):
    n_c = int((km_px["labels"] == c).sum())
    print(f"  Cluster {c+1}: {n_c:,} pixels  ({n_c/len(km_px['labels'])*100:.1f}%)")


# =============================================================================
#%% 10) K-MEANS POR ILHA
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — ESCALA DE ILHA")
print("="*65)

km_isl = run_kmeans(shap_islands, "ilha")
k_isl  = km_isl["k"]

for c in range(k_isl):
    n_c = int((km_isl["labels"] == c).sum())
    print(f"  Cluster {c+1}: {n_c:,} ilhas  ({n_c/len(km_isl['labels'])*100:.1f}%)")


# =============================================================================
#%% 11) EXPORTAR TIFs DE CLUSTER (grid original)
# =============================================================================

print("\nExportando TIFs de cluster ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

# TIF pixel a pixel
clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (km_px["labels"] + 1).astype("float32")
with rasterio.open(OUT_DIR / "uhi_cluster_pixels.tif", "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px
gc.collect()
print(f"  Salvo: uhi_cluster_pixels.tif")

# TIF por ilha — cada pixel recebe o cluster da sua ilha
isl_cluster_map = dict(zip(island_ids.tolist(),
                            (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_cluster_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "uhi_cluster_islands.tif", "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl
gc.collect()
print(f"  Salvo: uhi_cluster_islands.tif")


# =============================================================================
#%% 12) CSVs DE ESTATÍSTICAS POR CLUSTER
# =============================================================================

print("\nExportando CSVs de estatísticas por cluster ...")

def cluster_stats_csv(labels, profiles, k, path, extra_df=None):
    rows = []
    for c in range(k):
        mask_c = labels == c
        n_c    = int(mask_c.sum())
        row    = {"cluster": c + 1, "n": n_c,
                  "pct": round(n_c / len(labels) * 100, 2)}
        for fi, feat in enumerate(feature_names):
            row[f"shap_mean_{feat}"] = round(
                float(profiles[mask_c, fi].mean()), 5)
        if extra_df is not None:
            sub = extra_df[mask_c]
            row["area_km2_mean"]   = round(float(sub["area_km2"].mean()), 4)
            row["lst_mean_c_mean"] = round(float(sub["lst_mean"].mean()), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

cluster_stats_csv(km_px["labels"], shap_vals, k_px,
                  OUT_DIR / "cluster_stats_pixels.csv")
print(f"  Salvo: cluster_stats_pixels.csv")

cluster_stats_csv(km_isl["labels"], shap_islands, k_isl,
                  OUT_DIR / "cluster_stats_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print(f"  Salvo: cluster_stats_islands.csv")


# =============================================================================
#%% 13) GRÁFICOS — RADAR E BARRAS
# =============================================================================

print("\nGerando gráficos ...")

def plot_radar(labels, profiles, k, title, path):
    n_feats  = len(feature_names)
    mean_abs = np.array([
        np.abs(profiles[labels == c]).mean(axis=0) for c in range(k)
    ])
    feat_max = mean_abs.max(axis=0)
    feat_max[feat_max == 0] = 1.0
    norm_p   = mean_abs / feat_max

    angles = np.linspace(0, 2*np.pi, n_feats, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw=dict(polar=True))
    for c in range(k):
        vals = norm_p[c].tolist() + norm_p[c][:1].tolist()
        n_c  = int((labels == c).sum())
        ax.plot(angles, vals, color=CLUSTER_COLORS[c],
                linewidth=1.8, label=f"Cluster {c+1}  ({n_c:,})")
        ax.fill(angles, vals, color=CLUSTER_COLORS[c], alpha=0.12)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25","0.50","0.75","1.00"],
                       fontsize=6, color="gray")
    ax.set_ylim(0, 1)
    ax.grid(color="gray", alpha=0.3, linewidth=0.5)
    ax.set_title(title, fontweight="bold", fontsize=9, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12),
              fontsize=8, framealpha=0.8)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_barras(labels, profiles, k, title, path):
    prof_signed = np.array([
        profiles[labels == c].mean(axis=0) for c in range(k)
    ])
    feat_order = np.argsort(prof_signed.var(axis=0))
    x     = np.arange(len(feature_names))
    bar_w = 0.75 / k

    fig, ax = plt.subplots(
        figsize=(7, max(3.5, 0.42 * len(feature_names))),
        constrained_layout=True
    )
    for c in range(k):
        offset = (c - k / 2 + 0.5) * bar_w
        n_c    = int((labels == c).sum())
        ax.barh(x + offset, prof_signed[c][feat_order],
                height=bar_w * 0.88,
                color=CLUSTER_COLORS[c], alpha=0.85,
                label=f"Cluster {c+1}  ({n_c:,})")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_yticks(x)
    ax.set_yticklabels([labels_short[i] for i in feat_order], fontsize=8)
    ax.set_xlabel("SHAP médio (°C)", fontsize=9)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


plot_radar(km_px["labels"], shap_vals, k_px,
           f"Radar SHAP — pixel | K={k_px}",
           OUT_DIR / "radar_shap_pixels.png")
plot_radar(km_isl["labels"], shap_islands, k_isl,
           f"Radar SHAP — ilha | K={k_isl}",
           OUT_DIR / "radar_shap_islands.png")
plot_barras(km_px["labels"], shap_vals, k_px,
            f"Perfil SHAP por cluster — pixel | K={k_px}",
            OUT_DIR / "barras_shap_pixels.png")
plot_barras(km_isl["labels"], shap_islands, k_isl,
            f"Perfil SHAP por cluster — ilha | K={k_isl}",
            OUT_DIR / "barras_shap_islands.png")
print(f"  Salvos: radar e barras (pixel + ilha)")


# =============================================================================
#%% 14) MAPA DE CENTROIDES DAS ILHAS
# =============================================================================

print("\nGerando mapa de centroides ...")

def pixel_to_proj(r, c, tf):
    return float(c * tf.a + tf.c + tf.a / 2), float(r * tf.e + tf.f + tf.e / 2)

MAX_RADIUS_M = 4_000
max_sz       = float(stats_07["n_px"].max())

fig, ax = plt.subplots(figsize=(7, 7))
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=5)

legend_patches = []
for c in range(k_isl):
    mask_c   = km_isl["labels"] == c
    isl_in_c = island_ids[mask_c]

    for oid in isl_in_c:
        rows_isl = uhi_rows[uhi_obj_ids == int(oid)]
        cols_isl = uhi_cols[uhi_obj_ids == int(oid)]
        if len(rows_isl) == 0:
            continue
        xc, yc = pixel_to_proj(rows_isl.mean(), cols_isl.mean(), orig_transform)
        n_px    = int(stats_07.loc[stats_07["obj_id"] == oid, "n_px"].iloc[0])
        radius  = float(np.sqrt(n_px / max_sz)) * MAX_RADIUS_M * 10
        ax.add_patch(plt.Circle((xc, yc), radius,
                                color=CLUSTER_COLORS[c], alpha=0.55,
                                linewidth=0.3, edgecolor="white", zorder=6))

    legend_patches.append(mpatches.Patch(
        color=CLUSTER_COLORS[c],
        label=f"Cluster {c+1}  ({mask_c.sum():,} ilhas)"))

ax.set_aspect("equal")
ax.autoscale_view()
ax.legend(handles=legend_patches, fontsize=8,
          loc="lower right", framealpha=0.85)
ax.set_title(f"Tipologias UHI — escala de ilha | K={k_isl}\n"
             f"Centroides (∅ ∝ √n_pixels)",
             fontweight="bold", fontsize=9)
ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "mapa_clusters_islands.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Salvo: mapa_clusters_islands.png")


# =============================================================================
#%% 15) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08_shap_by_object.py")
print("="*65)
print(f"\n  Modelo          : {MODEL_NAME}")
print(f"  Pixels UHI      : {n_uhi_pixels:,}")
print(f"  Ilhas UHI       : {n_islands:,}")
print(f"\n  K-Means pixel   : K={k_px}  (silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha    : K={k_isl}  (silhouette={km_isl['best_sil']:.4f})")
print(f"\n  Exportados em   : {OUT_DIR}")
print(f"    shap_uhi_pixels.pkl")
print(f"    shap_uhi_islands.pkl")
print(f"    uhi_cluster_pixels.tif")
print(f"    uhi_cluster_islands.tif")
print(f"    cluster_stats_pixels.csv")
print(f"    cluster_stats_islands.csv")
print(f"    radar_shap_pixels.png  /  radar_shap_islands.png")
print(f"    barras_shap_pixels.png /  barras_shap_islands.png")
print(f"    mapa_clusters_islands.png")
print("="*65 + "\n")
