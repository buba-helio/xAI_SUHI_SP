# -*- coding: utf-8 -*-
"""
08g_sparse_pca.py — TCC UHI São Paulo
========================================
Sparse PCA sobre os valores SHAP dos pixels UHI, seguido de K-Means
sobre os componentes esparsos.

A Sparse PCA é uma variante da PCA que adiciona uma penalidade L1
(Lasso) sobre os loadings, forçando que a maioria das cargas seja
exatamente zero. O resultado são componentes onde apenas 1-3 features
têm carga diferente de zero — mais extremo que o Varimax, que apenas
concentra as cargas mas não as zera explicitamente.

Isso é útil quando se suspeita que cada componente representa um único
driver dominante, e as cargas residuais das demais features nos outros
métodos são ruído estatístico, não sinal real.

Parâmetro chave: ALPHA — controla a esparsidade.
  ALPHA=0   → equivalente à PCA convencional
  ALPHA=1   → esparsidade moderada
  ALPHA=10+ → esparsidade severa (pouquíssimas features com carga ≠ 0)

Pipeline:
  1) Carregar modelo RF e produtos do script 07
  2) Calcular SHAP em batches
  3) Remover NDMI
  4) Sparse PCA com múltiplos valores de ALPHA (análise de sensibilidade)
  5) Para cada ALPHA: reportar esparsidade e features ativas por componente
  6) K-Means sobre os componentes esparsos com o ALPHA escolhido
  7) Exportar TIFs, CSVs e gráficos

Saídas → outputs/3_analise_SHAP/08g_sparse_pca/
  sparsepca_sensitivity.png     — esparsidade e silhouette por ALPHA
  sparsepca_loadings.csv        — loadings do ALPHA final
  sparsepca_loadings.png        — heatmap dos loadings
  cluster_sparse_pixels.tif
  cluster_sparse_islands.tif
  cluster_stats_sparse_pixels.csv
  cluster_stats_sparse_islands.csv
  elbow_silhouette_pixels.png
  elbow_silhouette_islands.png
  radar_barras_pixels.png
  radar_barras_islands.png
  scatter_sparse.png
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
from sklearn.decomposition import SparsePCA, PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import shap

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08g — SPARSE PCA — TCC UHI São Paulo")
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
N_COMPONENTS      = 7       # mesmo que PCA@85% para comparação justa
K_RANGE           = range(3, 10)
NODATA_OUT        = -9999.0

# Valores de ALPHA para análise de sensibilidade
ALPHA_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
ALPHA_FINAL = 1.0   # ajustar após ver o gráfico de sensibilidade

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08g_sparse_pca"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo        : {MODEL_NAME}")
print(f"  Batch size    : {BATCH_SIZE:,}")
print(f"  K range       : {list(K_RANGE)}")
print(f"  N componentes : {N_COMPONENTS}")
print(f"  Alpha grid    : {ALPHA_GRID}")
print(f"  Alpha final   : {ALPHA_FINAL}")
print(f"  Saída         : {OUT_DIR}")


# =============================================================================
#%% 2) FUNÇÕES AUXILIARES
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


def sparsity(loadings):
    """Fração de cargas exatamente zero (ou < 1e-6)."""
    return float((np.abs(loadings) < 1e-6).mean())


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
#%% 7) REMOVER NDMI E NORMALIZAR
# =============================================================================

drop_idx      = [feature_names_all.index(f) for f in FEATURE_DROP
                 if f in feature_names_all]
keep_idx      = [i for i in range(n_feat_all) if i not in drop_idx]
feature_names = [feature_names_all[i] for i in keep_idx]
labels_short  = [LABELS_PT_SHORT.get(f, f) for f in feature_names]
n_features    = len(feature_names)
shap_vals     = shap_vals_all[:, keep_idx]

scaler    = StandardScaler()
shap_norm = scaler.fit_transform(shap_vals)

print(f"\nFeatures após remoção de {FEATURE_DROP}: {n_features}")


# =============================================================================
#%% 8) ANÁLISE DE SENSIBILIDADE AO ALPHA
# =============================================================================

print("\n" + "="*65)
print("SPARSE PCA — ANÁLISE DE SENSIBILIDADE AO ALPHA")
print("="*65)

# Amostra para silhouette na análise de sensibilidade (mais rápido)
N_ALPHA_SAMPLE = min(10_000, n_uhi_pixels)
idx_alpha = rng.choice(n_uhi_pixels, N_ALPHA_SAMPLE, replace=False)
shap_sample = shap_norm[idx_alpha]

sensitivity = []

print(f"\n  {'Alpha':>7}  {'Espars.':>8}  {'Feats ativas/comp':>20}  "
      f"{'Silhouette K=3':>15}")
print("  " + "-"*58)

for alpha in ALPHA_GRID:
    t0 = time.time()
    spa = SparsePCA(
        n_components = N_COMPONENTS,
        alpha        = alpha,
        random_state = SEED,
        n_jobs       = -1,
        max_iter     = 500,
        tol          = 1e-6,
    )
    scores_a = spa.fit_transform(shap_sample)
    L        = spa.components_.T    # (n_features, n_components)
    spar     = sparsity(L)
    n_active = float(np.mean((np.abs(L) >= 1e-6).sum(axis=0)))

    # Silhouette rápido com K=3
    sc_norm = StandardScaler().fit_transform(scores_a)
    km3     = KMeans(n_clusters=3, random_state=SEED, n_init=5)
    lbl3    = km3.fit_predict(sc_norm)
    sil3    = float(silhouette_score(sc_norm, lbl3, random_state=SEED))

    sensitivity.append({
        "alpha": alpha, "sparsity": spar,
        "features_per_comp": round(n_active, 1),
        "silhouette_k3": round(sil3, 4),
    })
    print(f"  {alpha:>7.1f}  {spar:>8.3f}  {n_active:>20.1f}  "
          f"{sil3:>15.4f}  ({time.time()-t0:.1f}s)")

df_sens = pd.DataFrame(sensitivity)

# Gráfico de sensibilidade
fig, ax1 = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax2 = ax1.twinx()
ax3 = ax1.twinx()
ax3.spines["right"].set_position(("outward", 55))

ax1.plot(df_sens["alpha"], df_sens["sparsity"],
         marker="o", color="steelblue", linewidth=1.8, label="Esparsidade")
ax2.plot(df_sens["alpha"], df_sens["features_per_comp"],
         marker="s", color="darkorange", linewidth=1.8,
         linestyle="--", label="Features ativas/comp")
ax3.plot(df_sens["alpha"], df_sens["silhouette_k3"],
         marker="^", color="green", linewidth=1.8,
         linestyle=":", label="Silhouette K=3")

ax1.axvline(ALPHA_FINAL, color="red", linestyle="--",
            linewidth=1.0, alpha=0.7, label=f"α={ALPHA_FINAL} (escolhido)")

ax1.set_xlabel("Alpha (penalidade L1)", fontsize=9)
ax1.set_ylabel("Esparsidade", fontsize=9, color="steelblue")
ax2.set_ylabel("Features ativas por componente", fontsize=9, color="darkorange")
ax3.set_ylabel("Silhouette K=3", fontsize=9, color="green")
ax1.tick_params(axis="y", labelcolor="steelblue", labelsize=8)
ax2.tick_params(axis="y", labelcolor="darkorange", labelsize=8)
ax3.tick_params(axis="y", labelcolor="green", labelsize=8)
ax1.set_xscale("log")
ax1.grid(alpha=0.25)

lines  = [ax1.lines[0], ax2.lines[0], ax3.lines[0], ax1.lines[1]]
labels = ["Esparsidade", "Features ativas/comp",
          "Silhouette K=3", f"α={ALPHA_FINAL} escolhido"]
ax1.legend(lines, labels, fontsize=8, loc="center left")
ax1.set_title(
    f"Sparse PCA — sensibilidade ao alpha\n"
    f"({N_COMPONENTS} componentes, amostra {N_ALPHA_SAMPLE:,} pixels)",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "sparsepca_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"\n  Salvo: sparsepca_sensitivity.png")


# =============================================================================
#%% 9) SPARSE PCA FINAL COM ALPHA ESCOLHIDO
# =============================================================================

print("\n" + "="*65)
print(f"SPARSE PCA FINAL  (alpha={ALPHA_FINAL})")
print("="*65)

print(f"\nAjustando Sparse PCA (alpha={ALPHA_FINAL}, todos os {n_uhi_pixels:,} pixels) ...")
t0 = time.time()

spa_final = SparsePCA(
    n_components = N_COMPONENTS,
    alpha        = ALPHA_FINAL,
    random_state = SEED,
    n_jobs       = -1,
    max_iter     = 1_000,
    tol          = 1e-6,
)
scores_px = spa_final.fit_transform(shap_norm)    # (n_pixels, N_COMPONENTS)
loadings  = spa_final.components_.T               # (n_features, N_COMPONENTS)

spar_final   = sparsity(loadings)
n_active_avg = float(np.mean((np.abs(loadings) >= 1e-6).sum(axis=0)))

print(f"  Concluído em {time.time()-t0:.1f}s")
print(f"  Esparsidade global : {spar_final:.3f}  "
      f"({spar_final*100:.1f}% das cargas = 0)")
print(f"  Features ativas/comp (média): {n_active_avg:.1f}")

# Reportar features ativas por componente
print(f"\n  Loadings Sparse PCA — features ativas por componente:")
for j in range(N_COMPONENTS):
    col    = loadings[:, j]
    active = [(labels_short[fi], col[fi])
              for fi in range(n_features) if abs(col[fi]) >= 1e-6]
    active.sort(key=lambda x: -abs(x[1]))
    active_str = "  |  ".join(f"{n} ({v:+.3f})" for n, v in active)
    if not active_str:
        active_str = "(todas zero)"
    print(f"    SC{j+1}: {active_str}")

# Salvar loadings
pd.DataFrame(
    loadings,
    index   = feature_names,
    columns = [f"SC{j+1}" for j in range(N_COMPONENTS)]
).round(4).to_csv(OUT_DIR / "sparsepca_loadings.csv")
print(f"\n  Salvo: sparsepca_loadings.csv")

# Heatmap dos loadings
fig, ax = plt.subplots(
    figsize=(max(6, N_COMPONENTS * 1.0), max(4, n_features * 0.55)),
    constrained_layout=True
)
im = ax.imshow(loadings, cmap="RdBu_r",
               vmin=-np.abs(loadings).max(),
               vmax= np.abs(loadings).max(),
               aspect="auto")
ax.set_xticks(range(N_COMPONENTS))
ax.set_xticklabels([f"SC{j+1}" for j in range(N_COMPONENTS)], fontsize=8)
ax.set_yticks(range(n_features))
ax.set_yticklabels(labels_short, fontsize=8)
for i in range(n_features):
    for j in range(N_COMPONENTS):
        val = loadings[i, j]
        if abs(val) >= 1e-6:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.5,
                    color="white" if abs(val) > 0.5*np.abs(loadings).max()
                    else "black")
        else:
            ax.text(j, i, "0", ha="center", va="center",
                    fontsize=6, color="#aaaaaa")
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Loading", fontsize=8)
ax.set_title(
    f"Loadings Sparse PCA  (α={ALPHA_FINAL})  —  "
    f"esparsidade={spar_final:.2f}\n"
    f"'0' = carga exatamente nula pela penalidade L1",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "sparsepca_loadings.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"  Salvo: sparsepca_loadings.png")


# =============================================================================
#%% 10) AGREGAR SCORES POR ILHA
# =============================================================================

print("\nAgregando scores por ilha ...")

id_to_idx      = {int(oid): i for i, oid in enumerate(island_ids)}
scores_isl     = np.zeros((n_islands, N_COMPONENTS), dtype="float32")
shap_isl_raw   = np.zeros((n_islands, n_features),   dtype="float32")

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    scores_isl[idx]   = scores_px[mask_isl].mean(axis=0)
    shap_isl_raw[idx] = shap_vals[mask_isl].mean(axis=0)

print(f"  Agregado para {n_islands:,} ilhas")


# =============================================================================
#%% 11) K-MEANS
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — SPARSE PCA")
print("="*65)

km_px  = run_kmeans(scores_px,  "pixel SparsePCA")
km_isl = run_kmeans(scores_isl, "ilha SparsePCA")

for c in range(km_px["k"]):
    n_c = int((km_px["labels"] == c).sum())
    print(f"  [pixel] Cluster {c+1}: {n_c:,}  ({n_c/n_uhi_pixels*100:.1f}%)")
for c in range(km_isl["k"]):
    n_c = int((km_isl["labels"] == c).sum())
    print(f"  [ilha]  Cluster {c+1}: {n_c:,}  ({n_c/n_islands*100:.1f}%)")


# =============================================================================
#%% 12) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (km_px["labels"] + 1).astype("float32")
with rasterio.open(OUT_DIR / "cluster_sparse_pixels.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_sparse_pixels.tif")

isl_map   = dict(zip(island_ids.tolist(), (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_sparse_islands.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_sparse_islands.tif")


# =============================================================================
#%% 13) CSVs
# =============================================================================

print("\nExportando CSVs ...")

def cluster_stats_csv(labels, shap_raw, k, feat_names, path, extra_df=None):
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
                  OUT_DIR / "cluster_stats_sparse_pixels.csv")
cluster_stats_csv(km_isl["labels"], shap_isl_raw, km_isl["k"],
                  feature_names,
                  OUT_DIR / "cluster_stats_sparse_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_sparse_pixels/islands.csv")


# =============================================================================
#%% 14) GRÁFICOS
# =============================================================================

print("\nGerando gráficos ...")

plot_elbow_silhouette(km_px,
    f"Sparse PCA (α={ALPHA_FINAL}) — Pixel | K={km_px['k']}",
    OUT_DIR / "elbow_silhouette_pixels.png")
plot_elbow_silhouette(km_isl,
    f"Sparse PCA (α={ALPHA_FINAL}) — Ilha | K={km_isl['k']}",
    OUT_DIR / "elbow_silhouette_islands.png")

plot_radar_barras(
    km_px["labels"],  shap_vals,    km_px["k"],  labels_short,
    f"SHAP por cluster Sparse PCA — Pixel | K={km_px['k']}",
    OUT_DIR / "radar_barras_pixels.png")
plot_radar_barras(
    km_isl["labels"], shap_isl_raw, km_isl["k"], labels_short,
    f"SHAP por cluster Sparse PCA — Ilha | K={km_isl['k']}",
    OUT_DIR / "radar_barras_islands.png")

# Scatter SC1 × SC2
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_res, scores, scale_label) in zip(axes, [
    (km_px,  scores_px,  "Pixel"),
    (km_isl, scores_isl, "Ilha"),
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
    ax.set_xlabel("SC1", fontsize=9)
    ax.set_ylabel("SC2", fontsize=9)
    ax.set_title(f"SC1 × SC2 Sparse PCA — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.7)
    ax.grid(alpha=0.2)
plt.suptitle(
    f"Scatter Sparse PCA  (α={ALPHA_FINAL}, {N_COMPONENTS} componentes)",
    fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "scatter_sparse.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Mapa raster
fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, (tif_path, km_res, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_sparse_pixels.tif",  km_px,  "Pixel"),
    (OUT_DIR / "cluster_sparse_islands.tif", km_isl, "Ilha"),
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
    ax.set_title(f"Clusters Sparse PCA — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.axis("off")
plt.suptitle(
    f"Tipologias UHI via Sparse PCA (α={ALPHA_FINAL}) — São Paulo",
    fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png", dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos todos os gráficos")


# =============================================================================
#%% 15) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08g_sparse_pca.py")
print("="*65)
print(f"\n  Modelo           : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP    : {n_features}  (NDMI excluído)")
print(f"  N componentes    : {N_COMPONENTS}")
print(f"  Alpha final      : {ALPHA_FINAL}")
print(f"  Esparsidade      : {spar_final:.3f}  "
      f"({spar_final*100:.1f}% das cargas = 0)")
print(f"  Features ativas  : {n_active_avg:.1f} por componente (média)")
print(f"\n  K-Means pixel    : K={km_px['k']}  "
      f"(silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha     : K={km_isl['k']}  "
      f"(silhouette={km_isl['best_sil']:.4f})")
print(f"\n  Exportados em    : {OUT_DIR}")
print(f"    sparsepca_sensitivity.png")
print(f"    sparsepca_loadings.csv  /  sparsepca_loadings.png")
print(f"    cluster_sparse_pixels.tif  /  cluster_sparse_islands.tif")
print(f"    cluster_stats_sparse_pixels/islands.csv")
print(f"    elbow_silhouette_pixels/islands.png")
print(f"    radar_barras_pixels/islands.png")
print(f"    scatter_sparse.png")
print(f"    mapa_clusters_raster.png")
print("="*65 + "\n")
