# -*- coding: utf-8 -*-
"""
08j_nested_kmeans.py — TCC UHI São Paulo
==========================================
Clusterização hierárquica em duas camadas usando K-Means global K=2
como critério de estratificação — sem threshold arbitrário.

Pipeline:
  Camada 1 — K-Means global K=2
    Agrupa todos os pixels em dois grupos pela estrutura dos dados.
    O cluster majoritário (~85%) tende a ser dominado por
    Vol. Construído + NDBI. O minoritário (~15%) é governado por
    outros drivers.

  Camada 2 — Sub-clusterização condicional
    Grupo 1 (majoritário): K-Means sobre as 8 features SECUNDÁRIAS
      (excluindo Vol. Construído e NDBI do espaço de clustering)
      → revela sub-tipologias dentro do regime construído
    Grupo 2 (minoritário): K-Means sobre todas as 10 features
      → revela drivers alternativos

  Gráficos SHAP:
    - Importância SHAP global (todos os pixels)
    - Importância SHAP por grupo (Grupo 1 e Grupo 2 lado a lado)
    - Beeswarm global + por grupo

Saídas → outputs/3_analise_SHAP/08j_nested_kmeans/
  shap_importance_global.png
  shap_importance_por_grupo.png
  shap_beeswarm_global.png
  shap_beeswarm_por_grupo.png
  elbow_silhouette_global.png
  elbow_silhouette_grupo1.png
  elbow_silhouette_grupo2.png
  radar_barras_grupo1.png
  radar_barras_grupo2.png
  scatter_pca_grupos.png
  cluster_nested_pixels.tif
  cluster_nested_islands.tif
  cluster_stats_nested_pixels.csv
  cluster_stats_nested_islands.csv
  mapa_clusters_raster.png
  mapa_clusters_islands.png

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
print("08j — NESTED K-MEANS — TCC UHI São Paulo")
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
NODATA_OUT        = -9999.0

# Features removidas do clustering do Grupo 1 (mas mantidas nos gráficos SHAP)
CONSTR_FEATURES   = ["GHSL_BuiltUpVolume", "NDBI"]

# K range para sub-clustering (começa em 2)
K_RANGE_SUB = range(2, 9)

# Amostra para beeswarm
N_BEESWARM = 3_000

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08j_nested_kmeans"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta — Grupo 1 em tons quentes, Grupo 2 em tons frios
COLORS_1 = ["#d62728", "#ff7f0e", "#e377c2", "#8c564b",
            "#ffbb78", "#f7b6d2", "#ff9896"]
COLORS_2 = ["#1f77b4", "#2ca02c", "#9467bd", "#17becf",
            "#aec7e8", "#98df8a", "#c5b0d5"]
COLOR_G1 = "#d62728"
COLOR_G2 = "#1f77b4"

print(f"\n  Modelo           : {MODEL_NAME}")
print(f"  Features drop    : {FEATURE_DROP}")
print(f"  Features constr. : {CONSTR_FEATURES}")
print(f"  K range sub      : {list(K_RANGE_SUB)}")
print(f"  Saída            : {OUT_DIR}")


# =============================================================================
#%% 2) FUNÇÕES AUXILIARES
# =============================================================================

def run_kmeans(profiles, k_range, label_str):
    print(f"\n  K-Means [{label_str}] — {len(profiles):,} observações")
    scaler      = StandardScaler()
    prof_norm   = scaler.fit_transform(profiles)
    k_vals      = list(k_range)
    silhouettes = []
    inertias    = []
    n_sil       = min(20_000, len(profiles))

    for k in k_vals:
        if len(profiles) < k + 1:
            silhouettes.append(0.0); inertias.append(np.inf); continue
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
    pca2     = PCA(n_components=2, random_state=SEED)
    emb_2d   = pca2.fit_transform(prof_norm)

    return {
        "labels": labels, "k": best_k, "best_sil": best_sil,
        "silhouettes": silhouettes, "inertias": inertias,
        "k_vals": k_vals, "emb_2d": emb_2d,
        "var_exp": pca2.explained_variance_ratio_,
    }


def plot_elbow_silhouette(km_res, title, path):
    k_vals = km_res["k_vals"]
    best_k = km_res["k"]
    fig, ax1 = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax2 = ax1.twinx()
    ax1.plot(k_vals, km_res["inertias"], marker="o",
             color="steelblue", linewidth=1.8, label="Inércia")
    ax2.plot(k_vals, km_res["silhouettes"], marker="s",
             color="red", linewidth=1.8, linestyle="--", label="Silhouette")
    ax2.axvline(best_k, color="black", linestyle=":",
                linewidth=1.0, alpha=0.6, label=f"K={best_k}")
    ax1.set_xlabel("K", fontsize=9)
    ax1.set_ylabel("Inércia", fontsize=9, color="steelblue")
    ax2.set_ylabel("Silhouette", fontsize=9, color="red")
    ax1.tick_params(axis="y", labelcolor="steelblue", labelsize=8)
    ax2.tick_params(axis="y", labelcolor="red", labelsize=8)
    ax1.set_xticks(k_vals)
    ax1.grid(alpha=0.25)
    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc="upper right")
    ax1.set_title(title, fontweight="bold", fontsize=9)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


def plot_radar_barras(labels, profiles, k, feat_labels, colors, title, path):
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
        col  = colors[c % len(colors)]
        ax_r.plot(angles, vals, color=col, linewidth=1.8,
                  label=f"Cluster {c+1}  ({n_c:,})")
        ax_r.fill(angles, vals, color=col, alpha=0.12)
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
        col    = colors[c % len(colors)]
        ax_b.barh(x + offset, prof_signed[c][feat_order],
                  height=bar_w * 0.88, color=col, alpha=0.85,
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


def plot_shap_importance(shap_arr, feat_labels, title, path, color="steelblue"):
    """Barras horizontais de mean(|SHAP|) por feature."""
    mean_abs   = np.abs(shap_arr).mean(axis=0)
    feat_order = np.argsort(mean_abs)
    fig, ax = plt.subplots(
        figsize=(6, max(3.5, 0.38 * len(feat_labels))),
        constrained_layout=True)
    ax.barh(range(len(feat_labels)),
            mean_abs[feat_order], color=color, alpha=0.85)
    ax.set_yticks(range(len(feat_labels)))
    ax.set_yticklabels([feat_labels[i] for i in feat_order], fontsize=9)
    ax.set_xlabel("mean(|SHAP|) em °C", fontsize=9)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


def plot_beeswarm(shap_arr, X_arr, feat_labels, title, path,
                  n_sample=N_BEESWARM):
    """Beeswarm SHAP — cor = valor da feature."""
    idx     = rng.choice(len(shap_arr), min(n_sample, len(shap_arr)),
                         replace=False)
    sv_s    = shap_arr[idx]
    xv_s    = X_arr[idx]
    n_f     = shap_arr.shape[1]
    order   = np.argsort(np.abs(shap_arr).mean(axis=0))

    fig, ax = plt.subplots(
        figsize=(7, max(4, 0.45 * n_f)), constrained_layout=True)
    for yi, fi in enumerate(order):
        sv   = sv_s[:, fi]
        fv   = xv_s[:, fi]
        fmin = np.nanpercentile(fv, 1)
        fmax = np.nanpercentile(fv, 99)
        nfv  = np.clip((fv - fmin) / (fmax - fmin + 1e-9), 0, 1)
        cols = plt.cm.RdYlBu_r(nfv)
        jit  = rng.uniform(-0.3, 0.3, size=len(sv))
        ax.scatter(sv, yi + jit, c=cols, s=3, alpha=0.4,
                   linewidths=0, rasterized=True)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_yticks(range(n_f))
    ax.set_yticklabels([feat_labels[i] for i in order], fontsize=9)
    ax.set_xlabel("Valor SHAP (°C)", fontsize=9)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.grid(axis="x", alpha=0.25, linewidth=0.4)
    sm = plt.cm.ScalarMappable(cmap="RdYlBu_r",
                               norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Valor feature\n(normalizado)", fontsize=7)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["baixo", "alto"], fontsize=7)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


# =============================================================================
#%% 3) CARREGAR MODELO RF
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
#%% 4) CARREGAR PRODUTOS DO SCRIPT 07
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
#%% 5) EXTRAIR FEATURES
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
#%% 6) CALCULAR SHAP EM BATCHES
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
#%% 7) REMOVER NDMI
# =============================================================================

drop_idx      = [feature_names_all.index(f) for f in FEATURE_DROP
                 if f in feature_names_all]
keep_idx      = [i for i in range(n_feat_all) if i not in drop_idx]
feature_names = [feature_names_all[i] for i in keep_idx]
labels_short  = [LABELS_PT_SHORT.get(f, f) for f in feature_names]
n_features    = len(feature_names)
shap_vals     = shap_vals_all[:, keep_idx]
X_uhi_kpt    = X_uhi[:, keep_idx]

print(f"\nFeatures após remoção de {FEATURE_DROP}: {n_features}")


# =============================================================================
#%% 8) GRÁFICOS SHAP GLOBAL
# =============================================================================

print("\n" + "="*65)
print("GRÁFICOS SHAP GLOBAL")
print("="*65)

plot_shap_importance(
    shap_vals, labels_short,
    f"Importância SHAP global — todos os pixels UHI  (n={n_uhi_pixels:,})\n"
    f"{MODEL_NAME}",
    OUT_DIR / "shap_importance_global.png"
)
print("  Salvo: shap_importance_global.png")

plot_beeswarm(
    shap_vals, X_uhi_kpt, labels_short,
    f"Beeswarm SHAP global — pixels UHI  (amostra={N_BEESWARM:,})\n"
    f"cor = valor da feature (azul=baixo, vermelho=alto)",
    OUT_DIR / "shap_beeswarm_global.png"
)
print("  Salvo: shap_beeswarm_global.png")


# =============================================================================
#%% 9) K-MEANS GLOBAL K=2 — ESTRATIFICAÇÃO
# =============================================================================

print("\n" + "="*65)
print("K-MEANS GLOBAL K=2 — ESTRATIFICAÇÃO")
print("="*65)

scaler_global = StandardScaler()
shap_norm     = scaler_global.fit_transform(shap_vals)

t0 = time.time()
km_global = KMeans(n_clusters=2, random_state=SEED, n_init=20)
global_labels = km_global.fit_predict(shap_norm)
sil_global = float(silhouette_score(shap_norm, global_labels,
                                    random_state=SEED,
                                    sample_size=20_000))
print(f"\n  K-Means global K=2  ({time.time()-t0:.1f}s)")
print(f"  Silhouette global   : {sil_global:.4f}")

# Identificar qual cluster é o majoritário (Grupo 1)
n0 = int((global_labels == 0).sum())
n1 = int((global_labels == 1).sum())
if n0 >= n1:
    grp1_label, grp2_label = 0, 1
else:
    grp1_label, grp2_label = 1, 0

mask_g1 = global_labels == grp1_label
mask_g2 = global_labels == grp2_label
n_g1    = int(mask_g1.sum())
n_g2    = int(mask_g2.sum())

print(f"\n  Grupo 1 (majoritário) : {n_g1:,}  ({n_g1/n_uhi_pixels*100:.1f}%)")
print(f"  Grupo 2 (minoritário) : {n_g2:,}  ({n_g2/n_uhi_pixels*100:.1f}%)")

# Elbow+silhouette do K global (apenas K=2, mas plotamos como referência)
pca2_global  = PCA(n_components=2, random_state=SEED)
emb_global   = pca2_global.fit_transform(shap_norm)
ve_global    = pca2_global.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
for gi, (mask, col, label) in enumerate([
    (mask_g1, COLOR_G1, f"Grupo 1  ({n_g1:,} — {n_g1/n_uhi_pixels*100:.1f}%)"),
    (mask_g2, COLOR_G2, f"Grupo 2  ({n_g2:,} — {n_g2/n_uhi_pixels*100:.1f}%)"),
]):
    n_plot = min(n_g1 if gi == 0 else n_g2, 15_000)
    idx_p  = (rng.choice(int(mask.sum()), n_plot, replace=False)
              if mask.sum() > n_plot else np.arange(int(mask.sum())))
    emb_g  = emb_global[mask][idx_p]
    ax.scatter(emb_g[:, 0], emb_g[:, 1], c=col, s=3,
               alpha=0.35, linewidths=0, rasterized=True, label=label)
ax.set_xlabel(f"PC1 ({ve_global[0]*100:.1f}%)", fontsize=9)
ax.set_ylabel(f"PC2 ({ve_global[1]*100:.1f}%)", fontsize=9)
ax.set_title(f"K-Means global K=2 — espaço SHAP\n"
             f"Silhouette={sil_global:.4f}",
             fontweight="bold", fontsize=9)
ax.legend(fontsize=8, markerscale=4, framealpha=0.8)
ax.grid(alpha=0.2)
plt.savefig(OUT_DIR / "scatter_pca_grupos.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: scatter_pca_grupos.png")


# =============================================================================
#%% 10) GRÁFICOS SHAP POR GRUPO
# =============================================================================

print("\nGerando gráficos SHAP por grupo ...")

# Importância SHAP lado a lado — global + grupo 1 + grupo 2
fig, axes = plt.subplots(1, 3, figsize=(14, max(4, 0.38 * n_features)),
                          constrained_layout=True)
for ax, (sv, title_ax, col) in zip(axes, [
    (shap_vals,        f"Global\n(n={n_uhi_pixels:,})",         "steelblue"),
    (shap_vals[mask_g1], f"Grupo 1 — majoritário\n(n={n_g1:,})", COLOR_G1),
    (shap_vals[mask_g2], f"Grupo 2 — minoritário\n(n={n_g2:,})", COLOR_G2),
]):
    mean_abs   = np.abs(sv).mean(axis=0)
    feat_order = np.argsort(mean_abs)
    ax.barh(range(n_features), mean_abs[feat_order],
            color=col, alpha=0.85)
    ax.set_yticks(range(n_features))
    ax.set_yticklabels([labels_short[i] for i in feat_order], fontsize=8)
    ax.set_xlabel("mean(|SHAP|) °C", fontsize=8)
    ax.set_title(title_ax, fontweight="bold", fontsize=9)
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)

plt.suptitle("Importância SHAP — Global vs Grupos\n"
             f"Grupo 1 = majoritário (regime construído)  |  "
             f"Grupo 2 = minoritário (drivers alternativos)",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "shap_importance_por_grupo.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: shap_importance_por_grupo.png")

# Beeswarm lado a lado — grupo 1 e grupo 2
fig, axes = plt.subplots(1, 2, figsize=(13, max(4, 0.45 * n_features)),
                          constrained_layout=True)
for ax, (sv, xv, mask, title_ax, col) in zip(axes, [
    (shap_vals[mask_g1], X_uhi_kpt[mask_g1], mask_g1,
     f"Grupo 1 — majoritário  (n={n_g1:,})", COLOR_G1),
    (shap_vals[mask_g2], X_uhi_kpt[mask_g2], mask_g2,
     f"Grupo 2 — minoritário  (n={n_g2:,})", COLOR_G2),
]):
    n_samp = min(N_BEESWARM, len(sv))
    idx    = rng.choice(len(sv), n_samp, replace=False)
    sv_s   = sv[idx]; xv_s = xv[idx]
    order  = np.argsort(np.abs(sv).mean(axis=0))
    for yi, fi in enumerate(order):
        sv_f  = sv_s[:, fi]
        fv    = xv_s[:, fi]
        fmin  = np.nanpercentile(fv, 1)
        fmax  = np.nanpercentile(fv, 99)
        nfv   = np.clip((fv-fmin)/(fmax-fmin+1e-9), 0, 1)
        cols  = plt.cm.RdYlBu_r(nfv)
        jit   = rng.uniform(-0.3, 0.3, size=len(sv_f))
        ax.scatter(sv_f, yi+jit, c=cols, s=3, alpha=0.4,
                   linewidths=0, rasterized=True)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_yticks(range(n_features))
    ax.set_yticklabels([labels_short[i] for i in order], fontsize=9)
    ax.set_xlabel("Valor SHAP (°C)", fontsize=9)
    ax.set_title(title_ax, fontweight="bold", fontsize=9, color=col)
    ax.grid(axis="x", alpha=0.25)

plt.suptitle("Beeswarm SHAP por grupo — cor = valor da feature\n"
             "(azul=baixo, vermelho=alto)",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "shap_beeswarm_por_grupo.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: shap_beeswarm_por_grupo.png")


# =============================================================================
#%% 11) SUB-CLUSTERIZAÇÃO — GRUPO 1
# =============================================================================

print("\n" + "="*65)
print(f"SUB-CLUSTERIZAÇÃO — GRUPO 1  ({n_g1:,} pixels)")
print("  Features secundárias (sem Vol. Constr. e NDBI)")
print("="*65)

constr_idx    = [feature_names.index(f) for f in CONSTR_FEATURES
                 if f in feature_names]
non_constr_idx = [i for i in range(n_features) if i not in constr_idx]
feat_names_1   = [feature_names[i] for i in non_constr_idx]
labels_short_1 = [labels_short[i]   for i in non_constr_idx]

shap_g1_sec   = shap_vals[mask_g1][:, non_constr_idx]  # clustering
shap_g1_full  = shap_vals[mask_g1]                     # para stats

km_1 = run_kmeans(shap_g1_sec, K_RANGE_SUB, "Grupo 1 — features secundárias")
k_1  = km_1["k"]

for c in range(k_1):
    n_c = int((km_1["labels"] == c).sum())
    print(f"  G1-{c+1}: {n_c:,}  ({n_c/n_g1*100:.1f}% do Grupo 1  |  "
          f"{n_c/n_uhi_pixels*100:.1f}% do total)")

plot_elbow_silhouette(
    km_1,
    f"Elbow + Silhouette — Grupo 1\n"
    f"Sub-clustering sobre {len(feat_names_1)} features secundárias",
    OUT_DIR / "elbow_silhouette_grupo1.png"
)
plot_radar_barras(
    km_1["labels"], shap_g1_sec, k_1, labels_short_1, COLORS_1,
    f"Grupo 1 (majoritário) — Sub-clusters | K={k_1}\n"
    f"Perfil SHAP das features secundárias (excl. Vol. Constr. e NDBI)",
    OUT_DIR / "radar_barras_grupo1.png"
)


# =============================================================================
#%% 12) SUB-CLUSTERIZAÇÃO — GRUPO 2
# =============================================================================

print("\n" + "="*65)
print(f"SUB-CLUSTERIZAÇÃO — GRUPO 2  ({n_g2:,} pixels)")
print("  Todas as features")
print("="*65)

shap_g2 = shap_vals[mask_g2]

km_2 = run_kmeans(shap_g2, K_RANGE_SUB, "Grupo 2 — todas as features")
k_2  = km_2["k"]

for c in range(k_2):
    n_c = int((km_2["labels"] == c).sum())
    print(f"  G2-{c+1}: {n_c:,}  ({n_c/n_g2*100:.1f}% do Grupo 2  |  "
          f"{n_c/n_uhi_pixels*100:.1f}% do total)")

plot_elbow_silhouette(
    km_2,
    f"Elbow + Silhouette — Grupo 2\n"
    f"Sub-clustering sobre todas as {n_features} features",
    OUT_DIR / "elbow_silhouette_grupo2.png"
)
plot_radar_barras(
    km_2["labels"], shap_g2, k_2, labels_short, COLORS_2,
    f"Grupo 2 (minoritário) — Sub-clusters | K={k_2}\n"
    f"Perfil SHAP completo",
    OUT_DIR / "radar_barras_grupo2.png"
)


# =============================================================================
#%% 13) TIPOLOGIA FINAL
# =============================================================================

# Label global: G1 sub-clusters = 0..k_1-1, G2 = k_1..k_1+k_2-1
final_labels = np.full(n_uhi_pixels, -1, dtype=int)
final_labels[mask_g1] = km_1["labels"]
final_labels[mask_g2] = km_2["labels"] + k_1

k_total       = k_1 + k_2
cluster_names = ([f"G1-{c+1}" for c in range(k_1)] +
                 [f"G2-{c+1}" for c in range(k_2)])
colors_all    = COLORS_1[:k_1] + COLORS_2[:k_2]

print(f"\n  Tipologia final : {k_total} tipos  "
      f"({k_1} do Grupo 1 + {k_2} do Grupo 2)")
for ci, name in enumerate(cluster_names):
    n_c = int((final_labels == ci).sum())
    print(f"    {name}: {n_c:,}  ({n_c/n_uhi_pixels*100:.1f}%)")


# =============================================================================
#%% 14) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (final_labels + 1).astype("float32")
with rasterio.open(OUT_DIR / "cluster_nested_pixels.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_nested_pixels.tif")

island_cluster_map = {}
for oid in island_ids:
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        island_cluster_map[int(oid)] = 0; continue
    vals, counts = np.unique(final_labels[mask_isl], return_counts=True)
    island_cluster_map[int(oid)] = int(vals[np.argmax(counts)]) + 1

clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in island_cluster_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_nested_islands.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_nested_islands.tif")


# =============================================================================
#%% 15) CSVs
# =============================================================================

print("\nExportando CSVs ...")

def nested_stats_csv(final_labels, shap_full, cluster_names,
                     feat_names, path, island_cluster_map=None,
                     stats_07=None, island_ids=None):
    rows = []
    for ci, name in enumerate(cluster_names):
        mask_c = final_labels == ci
        n_c    = int(mask_c.sum())
        grupo  = "G1" if ci < k_1 else "G2"
        row    = {"cluster_id": ci+1, "cluster_name": name,
                  "grupo": grupo, "n_pixels": n_c,
                  "pct_pixels": round(n_c/len(final_labels)*100, 2)}
        for fi, feat in enumerate(feat_names):
            row[f"shap_mean_{feat}"] = (
                round(float(shap_full[mask_c, fi].mean()), 5)
                if n_c > 0 else None)
        if island_cluster_map and stats_07 is not None:
            isl_cl  = np.array([island_cluster_map.get(int(o), 0)
                                 for o in island_ids])
            isl_in  = island_ids[isl_cl == ci+1]
            sub     = stats_07[stats_07["obj_id"].isin(isl_in)]
            row["n_islands"]     = len(isl_in)
            row["area_km2_mean"] = round(float(sub["area_km2"].mean()), 4) \
                                   if len(sub) > 0 else None
            row["lst_mean_c"]    = round(float(sub["lst_mean"].mean()), 3) \
                                   if len(sub) > 0 else None
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

nested_stats_csv(final_labels, shap_vals, cluster_names,
                 feature_names,
                 OUT_DIR / "cluster_stats_nested_pixels.csv",
                 island_cluster_map=island_cluster_map,
                 stats_07=stats_07, island_ids=island_ids)
print("  Salvo: cluster_stats_nested_pixels.csv")

id_to_idx    = {int(oid): i for i, oid in enumerate(island_ids)}
shap_isl_raw = np.zeros((n_islands, n_features), dtype="float32")
island_labels = np.array([island_cluster_map.get(int(o), 0)-1
                           for o in island_ids])
for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() > 0:
        shap_isl_raw[idx] = shap_vals[mask_isl].mean(axis=0)

nested_stats_csv(island_labels, shap_isl_raw, cluster_names,
                 feature_names,
                 OUT_DIR / "cluster_stats_nested_islands.csv",
                 island_cluster_map=island_cluster_map,
                 stats_07=stats_07, island_ids=island_ids)
print("  Salvo: cluster_stats_nested_islands.csv")


# =============================================================================
#%% 16) MAPAS
# =============================================================================

print("\nGerando mapas ...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
for ax, (tif_path, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_nested_pixels.tif",  "Pixel"),
    (OUT_DIR / "cluster_nested_islands.tif", "Ilha"),
]):
    with rasterio.open(tif_path) as src:
        clust_arr = src.read(1).astype("float32")
    img     = np.zeros((*clust_arr.shape, 4), dtype="float32")
    patches = []
    for ci, (name, col) in enumerate(zip(cluster_names, colors_all)):
        mask_c = clust_arr == (ci + 1)
        rgba   = plt.matplotlib.colors.to_rgba(col)
        for ch, val in enumerate(rgba[:3]):
            img[:, :, ch][mask_c] = val
        img[:, :, 3][mask_c] = 0.85
        n_c = int(mask_c.sum())
        patches.append(mpatches.Patch(color=col,
                                      label=f"{name}  ({n_c:,})"))
    ax.imshow(img, aspect="equal", interpolation="nearest")
    boundary.boundary.plot(ax=ax, edgecolor="black",
                           linewidth=0.8, zorder=5, aspect=None)
    ax.legend(handles=patches, fontsize=7, loc="lower right",
              framealpha=0.9, ncol=2)
    ax.set_title(
        f"Nested K-Means — {scale_label}\n"
        f"Tons quentes = Grupo 1  |  Tons frios = Grupo 2",
        fontweight="bold", fontsize=9)
    ax.axis("off")

plt.suptitle(
    f"Tipologias UHI — Nested K-Means  |  São Paulo\n"
    f"K global=2  |  G1: K={k_1}  |  G2: K={k_2}  |  "
    f"Total: {k_total} tipologias",
    fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png",
            dpi=200, bbox_inches="tight")
plt.show(); plt.close()

# Centroides
def pixel_to_proj(r, c, tf):
    return float(c*tf.a+tf.c+tf.a/2), float(r*tf.e+tf.f+tf.e/2)

max_sz = float(stats_07["n_px"].max())
fig, ax = plt.subplots(figsize=(8, 8))
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=5)
legend_patches = []

for ci, (name, col) in enumerate(zip(cluster_names, colors_all)):
    isl_cl  = np.array([island_cluster_map.get(int(o), 0) for o in island_ids])
    isl_in  = island_ids[isl_cl == ci+1]
    for oid in isl_in:
        rows_i = uhi_rows[uhi_obj_ids == int(oid)]
        cols_i = uhi_cols[uhi_obj_ids == int(oid)]
        if len(rows_i) == 0: continue
        xc, yc = pixel_to_proj(rows_i.mean(), cols_i.mean(), orig_transform)
        n_px   = int(stats_07.loc[stats_07["obj_id"]==oid, "n_px"].iloc[0])
        radius = float(np.sqrt(n_px/max_sz)) * 4_000 * 2
        ax.add_patch(plt.Circle((xc, yc), radius,
                                facecolor=col, alpha=0.6,
                                linewidth=0, zorder=6))
    legend_patches.append(mpatches.Patch(
        color=col, label=f"{name}  ({len(isl_in)} ilhas)"))

ax.set_aspect("equal"); ax.autoscale_view()
ax.legend(handles=legend_patches, fontsize=7.5,
          loc="lower right", framealpha=0.9, ncol=2)
ax.set_title(
    f"Centroides — Nested K-Means  |  {k_total} tipologias\n"
    f"Tons quentes = Grupo 1 (regime construído)  |  "
    f"Tons frios = Grupo 2 (drivers alternativos)",
    fontweight="bold", fontsize=9)
ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "mapa_clusters_islands.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos: mapa_clusters_raster.png  /  mapa_clusters_islands.png")


# =============================================================================
#%% 17) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08j_nested_kmeans.py")
print("="*65)
print(f"\n  Modelo              : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP       : {n_features}  (NDMI excluído)")
print(f"  K-Means global K=2  : silhouette={sil_global:.4f}")
print(f"\n  Grupo 1 (majoritário): {n_g1:,}  ({n_g1/n_uhi_pixels*100:.1f}%)")
print(f"    Sub-clustering: {len(feat_names_1)} features  "
      f"→ K={k_1}  (silhouette={km_1['best_sil']:.4f})")
for c in range(k_1):
    n_c = int((km_1["labels"] == c).sum())
    print(f"    G1-{c+1}: {n_c:,}  ({n_c/n_g1*100:.1f}%)")

print(f"\n  Grupo 2 (minoritário): {n_g2:,}  ({n_g2/n_uhi_pixels*100:.1f}%)")
print(f"    Sub-clustering: {n_features} features  "
      f"→ K={k_2}  (silhouette={km_2['best_sil']:.4f})")
for c in range(k_2):
    n_c = int((km_2["labels"] == c).sum())
    print(f"    G2-{c+1}: {n_c:,}  ({n_c/n_g2*100:.1f}%)")

print(f"\n  Tipologia final     : {k_total} tipos")
print(f"\n  Exportados em       : {OUT_DIR}")
print(f"    shap_importance_global.png")
print(f"    shap_importance_por_grupo.png")
print(f"    shap_beeswarm_global.png")
print(f"    shap_beeswarm_por_grupo.png")
print(f"    scatter_pca_grupos.png")
print(f"    elbow_silhouette_grupo1/2.png")
print(f"    radar_barras_grupo1/2.png")
print(f"    cluster_nested_pixels.tif  /  cluster_nested_islands.tif")
print(f"    cluster_stats_nested_pixels/islands.csv")
print(f"    mapa_clusters_raster.png  /  mapa_clusters_islands.png")
print("="*65 + "\n")
