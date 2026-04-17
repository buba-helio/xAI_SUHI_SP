# -*- coding: utf-8 -*-
"""
08f_pca_varimax.py — TCC UHI São Paulo
========================================
PCA com rotação Varimax sobre os valores SHAP dos pixels UHI,
seguido de K-Means sobre os scores rotacionados.

A rotação Varimax maximiza a variância das cargas ao quadrado em cada
componente, tendendo a produzir componentes onde poucas features têm
carga alta e as demais têm carga próxima de zero. Isso facilita a
interpretação — cada componente rotacionada tende a representar um
único driver ou grupo de drivers coerentes — e reduz o problema de
uma componente dominante que concentra toda a variância.

Pipeline:
  1) Carregar modelo RF e produtos do script 07
  2) Calcular SHAP em batches
  3) Remover NDMI (redundante, r=0.958 com NDBI)
  4) PCA sem rotação → selecionar N_COMPONENTS (@85% variância)
  5) Rotação Varimax sobre a matriz de loadings
  6) Projetar SHAP nos scores rotacionados
  7) K-Means sobre scores Varimax (pixel e ilha)
  8) Comparar loadings PCA vs Varimax
  9) Exportar TIFs, CSVs e gráficos

Saídas → outputs/3_analise_SHAP/08f_pca_varimax/
  loadings_pca.csv            — loadings antes da rotação
  loadings_varimax.csv        — loadings após rotação Varimax
  loadings_comparison.png     — heatmap PCA vs Varimax lado a lado
  cluster_varimax_pixels.tif
  cluster_varimax_islands.tif
  cluster_stats_varimax_pixels.csv
  cluster_stats_varimax_islands.csv
  elbow_silhouette_pixels.png
  elbow_silhouette_islands.png
  radar_barras_pixels.png
  radar_barras_islands.png
  scatter_varimax.png
  mapa_clusters_raster.png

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
print("08f — PCA VARIMAX — TCC UHI São Paulo")
print("="*65)

np.random.seed(SEED)
rng = np.random.default_rng(SEED)


# =============================================================================
#%% 1) PARÂMETROS
# =============================================================================

MODEL_NAME        = "Actionable_11"
BATCH_SIZE        = 5_000
N_ESTIMATORS_SHAP = 200
FEATURE_DROP      = ["NDMI"]
VAR_THRESHOLD     = 0.85   # % variância acumulada para selecionar N_COMPONENTS
K_RANGE           = range(3, 10)
VARIMAX_ITER      = 1_000  # máx iterações da rotação Varimax
NODATA_OUT        = -9999.0

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08f_pca_varimax"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo        : {MODEL_NAME}")
print(f"  Batch size    : {BATCH_SIZE:,}")
print(f"  K range       : {list(K_RANGE)}")
print(f"  Drop inicial  : {FEATURE_DROP}")
print(f"  Var threshold : {VAR_THRESHOLD*100:.0f}%")
print(f"  Saída         : {OUT_DIR}")


# =============================================================================
#%% 2) ROTAÇÃO VARIMAX — implementação própria
# =============================================================================

def varimax(loadings, max_iter=1_000, tol=1e-6):
    """
    Rotação Varimax ortogonal sobre a matriz de loadings (p × k).
    Maximiza a variância das cargas ao quadrado em cada componente.
    Retorna (loadings_rotacionados, matriz_de_rotação).
    """
    p, k = loadings.shape
    rotation = np.eye(k)

    for iteration in range(max_iter):
        rotation_old = rotation.copy()
        for i in range(k):
            for j in range(i + 1, k):
                # Par (i, j): encontrar ângulo de rotação ótimo
                x = loadings @ rotation[:, i]
                y = loadings @ rotation[:, j]

                u   = x**2 - y**2
                v   = 2 * x * y
                A   = np.sum(u)
                B   = np.sum(v)
                C   = np.sum(u**2 - v**2)
                D   = np.sum(u * v)
                num = D - (2 * A * B) / p
                den = C - (A**2 - B**2) / p

                if abs(den) < 1e-12:
                    continue

                theta = 0.25 * np.arctan2(num, den)
                cos_t = np.cos(theta)
                sin_t = np.sin(theta)

                # Girar colunas i e j
                rot_ij = np.eye(k)
                rot_ij[i, i] =  cos_t
                rot_ij[j, j] =  cos_t
                rot_ij[i, j] = -sin_t
                rot_ij[j, i] =  sin_t
                rotation = rotation @ rot_ij

        delta = np.max(np.abs(rotation - rotation_old))
        if delta < tol:
            print(f"  Varimax convergiu em {iteration+1} iterações")
            break
    else:
        print(f"  Varimax não convergiu em {max_iter} iterações "
              f"(delta final = {delta:.2e})")

    loadings_rot = loadings @ rotation
    return loadings_rot, rotation


# =============================================================================
#%% 3) FUNÇÕES AUXILIARES
# =============================================================================

def run_kmeans(profiles, label_str):
    print(f"\n  K-Means [{label_str}] — {len(profiles):,} observações")
    scaler      = StandardScaler()
    prof_norm   = scaler.fit_transform(profiles)
    k_vals      = list(K_RANGE)
    silhouettes = []
    inertias    = []
    n_sil       = min(20_000, len(profiles))

    for k in k_vals:
        t0  = time.time()
        km  = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        lbl = km.fit_predict(prof_norm)
        inertias.append(float(km.inertia_))
        idx_sil = (rng.choice(len(profiles), n_sil, replace=False)
                   if len(profiles) > n_sil else np.arange(len(profiles)))
        sil = float(silhouette_score(
            prof_norm[idx_sil], lbl[idx_sil], random_state=SEED))
        silhouettes.append(sil)
        print(f"    K={k}  inércia={km.inertia_:>12.1f}  "
              f"silhouette={sil:.4f}  ({time.time()-t0:.1f}s)")

    best_k   = k_vals[int(np.argmax(silhouettes))]
    best_sil = max(silhouettes)
    print(f"  → Melhor K={best_k}  (silhouette={best_sil:.4f})")

    km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    labels   = km_final.fit_predict(prof_norm)

    return {
        "labels": labels, "k": best_k, "best_sil": best_sil,
        "silhouettes": silhouettes, "inertias": inertias,
        "k_vals": k_vals, "prof_norm": prof_norm,
    }


def plot_elbow_silhouette(km_res, title, path):
    k_vals = km_res["k_vals"]
    best_k = km_res["k"]
    fig, ax1 = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    ax2 = ax1.twinx()
    ax1.plot(k_vals, km_res["inertias"], marker="o",
             color="steelblue", linewidth=1.8)
    ax2.plot(k_vals, km_res["silhouettes"], marker="s",
             color="red", linewidth=1.8, linestyle="--")
    ax2.axvline(best_k, color="black", linestyle=":",
                linewidth=1.0, alpha=0.6, label=f"K={best_k}")
    ax1.set_xlabel("K", fontsize=9)
    ax1.set_ylabel("Inércia", fontsize=9, color="steelblue")
    ax2.set_ylabel("Silhouette", fontsize=9, color="red")
    ax1.tick_params(axis="y", labelcolor="steelblue", labelsize=8)
    ax2.tick_params(axis="y", labelcolor="red", labelsize=8)
    ax1.set_xticks(k_vals)
    ax1.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="upper right")
    ax1.set_title(title, fontweight="bold", fontsize=9)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


def plot_radar_barras(labels, profiles, k, feat_labels, title, path):
    n_feats  = profiles.shape[1]
    mean_abs = np.array([
        np.abs(profiles[labels == c]).mean(axis=0) for c in range(k)
    ])
    feat_max = mean_abs.max(axis=0)
    feat_max[feat_max == 0] = 1.0
    norm_p   = mean_abs / feat_max

    prof_signed = np.array([
        profiles[labels == c].mean(axis=0) for c in range(k)
    ])
    feat_order = np.argsort(prof_signed.var(axis=0))

    fig = plt.figure(figsize=(12, max(4.5, 0.38 * n_feats + 2)),
                     constrained_layout=True)
    ax_r = fig.add_subplot(121, polar=True)
    ax_b = fig.add_subplot(122)

    angles  = np.linspace(0, 2*np.pi, n_feats, endpoint=False).tolist()
    angles += angles[:1]
    for c in range(k):
        vals = norm_p[c].tolist() + norm_p[c][:1].tolist()
        n_c  = int((labels == c).sum())
        ax_r.plot(angles, vals, color=CLUSTER_COLORS[c],
                  linewidth=1.8, label=f"Cluster {c+1}  ({n_c:,})")
        ax_r.fill(angles, vals, color=CLUSTER_COLORS[c], alpha=0.12)
    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(feat_labels, fontsize=7.5)
    ax_r.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_r.set_yticklabels(["0.25","0.50","0.75","1.00"],
                          fontsize=5.5, color="gray")
    ax_r.set_ylim(0, 1)
    ax_r.grid(color="gray", alpha=0.3, linewidth=0.5)
    ax_r.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12),
                fontsize=7.5, framealpha=0.8)

    x     = np.arange(n_feats)
    bar_w = 0.75 / k
    for c in range(k):
        offset = (c - k / 2 + 0.5) * bar_w
        n_c    = int((labels == c).sum())
        ax_b.barh(x + offset, prof_signed[c][feat_order],
                  height=bar_w * 0.88,
                  color=CLUSTER_COLORS[c], alpha=0.85,
                  label=f"Cluster {c+1}  ({n_c:,})")
    ax_b.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax_b.set_yticks(x)
    ax_b.set_yticklabels([feat_labels[i] for i in feat_order], fontsize=8)
    ax_b.set_xlabel("SHAP médio (°C)", fontsize=9)
    ax_b.legend(fontsize=8, framealpha=0.8)
    ax_b.grid(axis="x", alpha=0.3, linewidth=0.4)

    plt.suptitle(title, fontweight="bold", fontsize=10)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


# =============================================================================
#%% 4) CARREGAR MODELO RF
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


# =============================================================================
#%% 5) CARREGAR PRODUTOS DO SCRIPT 07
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


# =============================================================================
#%% 6) EXTRAIR FEATURES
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
    valid        = ~nan_mask
    X_uhi        = X_uhi[valid]
    uhi_rows     = uhi_rows[valid]
    uhi_cols     = uhi_cols[valid]
    uhi_obj_ids  = uhi_obj_ids[valid]
    n_uhi_pixels = len(uhi_rows)
    print(f"  {nan_mask.sum():,} pixels com NaN excluídos")


# =============================================================================
#%% 7) CALCULAR SHAP EM BATCHES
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
#%% 8) REMOVER NDMI
# =============================================================================

drop_idx      = [feature_names_all.index(f) for f in FEATURE_DROP
                 if f in feature_names_all]
keep_idx      = [i for i in range(n_feat_all) if i not in drop_idx]
feature_names = [feature_names_all[i] for i in keep_idx]
labels_short  = [LABELS_PT_SHORT.get(f, f) for f in feature_names]
n_features    = len(feature_names)
shap_vals     = shap_vals_all[:, keep_idx]

print(f"\nFeatures após remoção de {FEATURE_DROP}: {n_features}")


# =============================================================================
#%% 9) PCA SEM ROTAÇÃO → SELECIONAR N_COMPONENTS
# =============================================================================

print("\n" + "="*65)
print("PCA + ROTAÇÃO VARIMAX")
print("="*65)

scaler    = StandardScaler()
shap_norm = scaler.fit_transform(shap_vals)

# PCA completa para decidir N_COMPONENTS
pca_full  = PCA(random_state=SEED)
pca_full.fit(shap_norm)
cum_var   = np.cumsum(pca_full.explained_variance_ratio_)
n_comp    = int(np.searchsorted(cum_var, VAR_THRESHOLD) + 1)

print(f"\n  Variância acumulada por componente:")
for i, (ev, cv) in enumerate(
        zip(pca_full.explained_variance_ratio_, cum_var)):
    marker = "  ← corte" if i == n_comp - 1 else ""
    print(f"    PC{i+1:2d}: {ev*100:5.1f}%  (acum={cv*100:.1f}%){marker}")
    if cv >= VAR_THRESHOLD + 0.05:
        break

# PCA com N_COMPONENTS
pca_red   = PCA(n_components=n_comp, random_state=SEED)
scores_pca = pca_red.fit_transform(shap_norm)      # (n_pixels, n_comp)
loadings_pca = pca_red.components_.T               # (n_features, n_comp)

print(f"\n  N componentes selecionados : {n_comp}  "
      f"(variância acumulada = {cum_var[n_comp-1]*100:.1f}%)")
print(f"  Loadings PCA : {loadings_pca.shape}")


# =============================================================================
#%% 10) ROTAÇÃO VARIMAX
# =============================================================================

print(f"\nAplicando rotação Varimax ...")
t0 = time.time()

loadings_var, rotation_matrix = varimax(loadings_pca, max_iter=VARIMAX_ITER)
scores_var = shap_norm @ loadings_var    # projeção nos loadings rotacionados

print(f"  Concluído em {time.time()-t0:.1f}s")
print(f"  Scores Varimax : {scores_var.shape}")

# Normalizar scores para comparação justa no K-Means
# (Varimax não preserva variância por componente — normalizar novamente)
scores_var_std = StandardScaler().fit_transform(scores_var)

# Reportar as cargas mais altas por componente
print(f"\n  Loadings Varimax — top features por componente:")
for j in range(n_comp):
    col = loadings_var[:, j]
    top = np.argsort(np.abs(col))[::-1][:3]
    top_str = "  |  ".join(
        f"{labels_short[fi]} ({col[fi]:+.3f})" for fi in top
    )
    print(f"    RC{j+1}: {top_str}")

# Salvar loadings
pd.DataFrame(
    loadings_pca,
    index=feature_names,
    columns=[f"PC{j+1}" for j in range(n_comp)]
).round(4).to_csv(OUT_DIR / "loadings_pca.csv")

pd.DataFrame(
    loadings_var,
    index=feature_names,
    columns=[f"RC{j+1}" for j in range(n_comp)]
).round(4).to_csv(OUT_DIR / "loadings_varimax.csv")

print(f"\n  Salvos: loadings_pca.csv  /  loadings_varimax.csv")


# =============================================================================
#%% 11) GRÁFICO — LOADINGS PCA vs VARIMAX
# =============================================================================

print("\nGerando gráfico de loadings ...")

fig, axes = plt.subplots(1, 2, figsize=(max(9, n_comp * 1.3), 5),
                         constrained_layout=True)

for ax, (L, title_ax, col_prefix) in zip(axes, [
    (loadings_pca, "Loadings PCA (sem rotação)", "PC"),
    (loadings_var, "Loadings Varimax (rotacionado)", "RC"),
]):
    im = ax.imshow(L, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n_comp))
    ax.set_xticklabels([f"{col_prefix}{j+1}" for j in range(n_comp)],
                       fontsize=8)
    ax.set_yticks(range(n_features))
    ax.set_yticklabels(labels_short, fontsize=8)
    for i in range(n_features):
        for j in range(n_comp):
            val = L[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6,
                    color="white" if abs(val) > 0.5 else "black")
    ax.set_title(title_ax, fontweight="bold", fontsize=9)

cbar = fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02)
cbar.set_label("Loading", fontsize=8)
plt.suptitle(
    "Comparação de loadings — PCA vs Varimax\n"
    "Varimax concentra cargas altas em poucas features por componente",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "loadings_comparison.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: loadings_comparison.png")


# =============================================================================
#%% 12) AGREGAR SCORES VARIMAX POR ILHA
# =============================================================================

print("\nAgregando scores Varimax por ilha ...")

id_to_idx      = {int(oid): i for i, oid in enumerate(island_ids)}
scores_var_isl = np.zeros((n_islands, n_comp),    dtype="float32")
shap_isl_raw   = np.zeros((n_islands, n_features), dtype="float32")

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    scores_var_isl[idx] = scores_var[mask_isl].mean(axis=0)
    shap_isl_raw[idx]   = shap_vals[mask_isl].mean(axis=0)

print(f"  Agregado para {n_islands:,} ilhas")


# =============================================================================
#%% 13) K-MEANS SOBRE SCORES VARIMAX
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — SCORES VARIMAX")
print("="*65)

km_px  = run_kmeans(scores_var_std,  "pixel Varimax")
km_isl = run_kmeans(scores_var_isl,  "ilha Varimax")

for c in range(km_px["k"]):
    n_c = int((km_px["labels"] == c).sum())
    print(f"  [pixel] Cluster {c+1}: {n_c:,}  ({n_c/n_uhi_pixels*100:.1f}%)")
for c in range(km_isl["k"]):
    n_c = int((km_isl["labels"] == c).sum())
    print(f"  [ilha]  Cluster {c+1}: {n_c:,}  ({n_c/n_islands*100:.1f}%)")


# =============================================================================
#%% 14) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (km_px["labels"] + 1).astype("float32")
with rasterio.open(OUT_DIR / "cluster_varimax_pixels.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_varimax_pixels.tif")

isl_map   = dict(zip(island_ids.tolist(), (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_varimax_islands.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_varimax_islands.tif")


# =============================================================================
#%% 15) CSVs
# =============================================================================

print("\nExportando CSVs ...")

def cluster_stats_csv(labels, shap_raw, k, feat_names, path, extra_df=None):
    """Estatísticas em espaço SHAP original para interpretabilidade."""
    rows = []
    for c in range(k):
        mask_c = labels == c
        n_c    = int(mask_c.sum())
        row    = {"cluster": c+1, "n": n_c,
                  "pct": round(n_c / len(labels) * 100, 2)}
        for fi, feat in enumerate(feat_names):
            row[f"shap_mean_{feat}"] = round(
                float(shap_raw[mask_c, fi].mean()), 5)
        if extra_df is not None:
            sub = extra_df[mask_c]
            row["area_km2_mean"]   = round(float(sub["area_km2"].mean()), 4)
            row["lst_mean_c_mean"] = round(float(sub["lst_mean"].mean()), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

cluster_stats_csv(km_px["labels"],  shap_vals,    km_px["k"],
                  feature_names,
                  OUT_DIR / "cluster_stats_varimax_pixels.csv")
cluster_stats_csv(km_isl["labels"], shap_isl_raw, km_isl["k"],
                  feature_names,
                  OUT_DIR / "cluster_stats_varimax_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_varimax_pixels/islands.csv")


# =============================================================================
#%% 16) GRÁFICOS DE CLUSTER
# =============================================================================

print("\nGerando gráficos de cluster ...")

plot_elbow_silhouette(km_px,
    f"Varimax — Pixel | {n_comp} componentes | K={km_px['k']}",
    OUT_DIR / "elbow_silhouette_pixels.png")
plot_elbow_silhouette(km_isl,
    f"Varimax — Ilha | {n_comp} componentes | K={km_isl['k']}",
    OUT_DIR / "elbow_silhouette_islands.png")

# Radar+barras em espaço SHAP original
plot_radar_barras(
    km_px["labels"],  shap_vals,    km_px["k"],  labels_short,
    f"SHAP por cluster Varimax — Pixel | K={km_px['k']}",
    OUT_DIR / "radar_barras_pixels.png")
plot_radar_barras(
    km_isl["labels"], shap_isl_raw, km_isl["k"], labels_short,
    f"SHAP por cluster Varimax — Ilha | K={km_isl['k']}",
    OUT_DIR / "radar_barras_islands.png")

# Scatter RC1 × RC2
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_res, scores, scale_label) in zip(axes, [
    (km_px,  scores_var,     "Pixel"),
    (km_isl, scores_var_isl, "Ilha"),
]):
    k      = km_res["k"]
    labels = km_res["labels"]
    n_plot = min(len(labels), 15_000)
    idx_p  = (rng.choice(len(labels), n_plot, replace=False)
              if len(labels) > n_plot else np.arange(len(labels)))
    for c in range(k):
        mask = labels[idx_p] == c
        ax.scatter(scores[idx_p][mask, 0], scores[idx_p][mask, 1],
                   c=CLUSTER_COLORS[c], s=3, alpha=0.35,
                   linewidths=0, rasterized=True, label=f"Cluster {c+1}")
    ax.set_xlabel("RC1", fontsize=9)
    ax.set_ylabel("RC2", fontsize=9)
    ax.set_title(f"RC1 × RC2 Varimax — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.7)
    ax.grid(alpha=0.2)
plt.suptitle(f"Scatter Varimax — {n_comp} componentes rotacionadas",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "scatter_varimax.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Mapa raster
fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, (tif_path, km_res, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_varimax_pixels.tif",  km_px,  "Pixel"),
    (OUT_DIR / "cluster_varimax_islands.tif", km_isl, "Ilha"),
]):
    k = km_res["k"]
    with rasterio.open(tif_path) as src:
        clust_arr = src.read(1).astype("float32")
    img = np.zeros((*clust_arr.shape, 4), dtype="float32")
    for c in range(k):
        mask_c = clust_arr == (c + 1)
        rgba   = plt.matplotlib.colors.to_rgba(CLUSTER_COLORS[c])
        for ch, val in enumerate(rgba[:3]):
            img[:, :, ch][mask_c] = val
        img[:, :, 3][mask_c] = 0.85
    ax.imshow(img, aspect="equal", interpolation="nearest")
    boundary.boundary.plot(ax=ax, edgecolor="black",
                           linewidth=0.8, zorder=5, aspect=None)
    patches = [mpatches.Patch(color=CLUSTER_COLORS[c],
                              label=f"Cluster {c+1}") for c in range(k)]
    ax.legend(handles=patches, fontsize=8, loc="lower right", framealpha=0.85)
    ax.set_title(f"Clusters Varimax — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.axis("off")
plt.suptitle(
    f"Tipologias UHI via PCA Varimax ({n_comp} componentes) — São Paulo",
    fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png", dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos todos os gráficos")


# =============================================================================
#%% 17) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08f_pca_varimax.py")
print("="*65)
print(f"\n  Modelo           : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP    : {n_features}  (NDMI excluído)")
print(f"  N componentes    : {n_comp}  "
      f"(variância acumulada = {cum_var[n_comp-1]*100:.1f}%)")
print(f"\n  K-Means pixel    : K={km_px['k']}  "
      f"(silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha     : K={km_isl['k']}  "
      f"(silhouette={km_isl['best_sil']:.4f})")
print(f"\n  Exportados em    : {OUT_DIR}")
print(f"    loadings_pca.csv  /  loadings_varimax.csv")
print(f"    loadings_comparison.png")
print(f"    cluster_varimax_pixels.tif  /  cluster_varimax_islands.tif")
print(f"    cluster_stats_varimax_pixels/islands.csv")
print(f"    elbow_silhouette_pixels/islands.png")
print(f"    radar_barras_pixels/islands.png")
print(f"    scatter_varimax.png")
print(f"    mapa_clusters_raster.png")
print("="*65 + "\n")
