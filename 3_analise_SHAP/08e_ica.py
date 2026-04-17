# -*- coding: utf-8 -*-
"""
08e_ica.py — TCC UHI São Paulo
================================
Independent Component Analysis (ICA) sobre os valores SHAP dos pixels
UHI, seguido de K-Means sobre as componentes independentes.

A ICA diferencia-se da PCA por buscar componentes estatisticamente
*independentes* (não apenas descorrelacionadas). Para dados SHAP onde
um driver é universal e domina a primeira componente da PCA, a ICA
tende a isolá-lo numa componente separada e distribuir os demais
drivers de forma mais informativa nas componentes restantes.

Pipeline:
  1) Carregar modelo RF e produtos do script 07
  2) Calcular SHAP em batches
  3) Remover NDMI (redundante, r=0.958 com NDBI)
  4) Aplicar ICA com N_COMPONENTS componentes independentes
  5) K-Means sobre as componentes ICA (pixel e ilha)
  6) Comparar com PCA equivalente (mesmo N_COMPONENTS)
  7) Exportar TIFs, CSVs e gráficos

Saídas → outputs/3_analise_SHAP/08e_ica/
  ica_components_pixels.csv     — projeção ICA por pixel
  ica_mixing_matrix.png         — matriz de mistura (loadings ICA)
  ica_vs_pca_kurtosis.png       — curtose por componente ICA vs PCA
  cluster_ica_pixels.tif
  cluster_ica_islands.tif
  cluster_stats_ica_pixels.csv
  cluster_stats_ica_islands.csv
  elbow_silhouette_pixels.png
  elbow_silhouette_islands.png
  radar_barras_pixels.png
  radar_barras_islands.png
  scatter_ica.png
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
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import shap

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08e — ICA — TCC UHI São Paulo")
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
N_COMPONENTS      = 7      # componentes ICA — mesmo que PCA@85% para comparação
K_RANGE           = range(3, 10)
NODATA_OUT        = -9999.0

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08e_ica"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo        : {MODEL_NAME}")
print(f"  Batch size    : {BATCH_SIZE:,}")
print(f"  K range       : {list(K_RANGE)}")
print(f"  Drop inicial  : {FEATURE_DROP}")
print(f"  N componentes : {N_COMPONENTS}")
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
    """Radar + barras lado a lado usando perfis SHAP originais por cluster."""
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
#%% 7) REMOVER NDMI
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
#%% 8) ICA — ESCALA DE PIXEL
# =============================================================================

print("\n" + "="*65)
print(f"ICA — {N_COMPONENTS} COMPONENTES INDEPENDENTES")
print("="*65)

# Normalizar antes da ICA
scaler_ica  = StandardScaler()
shap_scaled = scaler_ica.fit_transform(shap_vals)

# Aplicar ICA
print(f"\nAjustando ICA (n_components={N_COMPONENTS}) ...")
t0 = time.time()
ica = FastICA(
    n_components  = N_COMPONENTS,
    random_state  = SEED,
    max_iter      = 1_000,
    tol           = 1e-4,
    whiten        = "unit-variance",
)
shap_ica_px = ica.fit_transform(shap_scaled)  # (n_pixels, N_COMPONENTS)
print(f"  ICA convergida em {time.time()-t0:.1f}s")
print(f"  Matriz de mistura : {ica.mixing_.shape}")

# Curtose por componente — mede o grau de não-gaussianidade
# (ICA maximiza curtose; maior curtose = componente mais independente)
kurtosis_ica = np.array([
    float(pd.Series(shap_ica_px[:, c]).kurt())
    for c in range(N_COMPONENTS)
])
print(f"\n  Curtose por componente ICA:")
for c in np.argsort(kurtosis_ica)[::-1]:
    print(f"    IC{c+1}: {kurtosis_ica[c]:>8.3f}")

# Comparação com PCA (mesmo número de componentes)
pca_comp = PCA(n_components=N_COMPONENTS, random_state=SEED)
shap_pca_px = pca_comp.fit_transform(shap_scaled)
kurtosis_pca = np.array([
    float(pd.Series(shap_pca_px[:, c]).kurt())
    for c in range(N_COMPONENTS)
])
print(f"\n  Curtose por componente PCA (referência):")
for c in range(N_COMPONENTS):
    print(f"    PC{c+1}: {kurtosis_pca[c]:>8.3f}  "
          f"(variância={pca_comp.explained_variance_ratio_[c]*100:.1f}%)")


# =============================================================================
#%% 9) GRÁFICOS ICA — MATRIZ DE MISTURA E CURTOSE
# =============================================================================

print("\nGerando gráficos ICA ...")

# Matriz de mistura — mostra como cada componente independente se combina
# para reconstituir cada feature SHAP original
fig, ax = plt.subplots(
    figsize=(max(6, N_COMPONENTS * 0.9), max(5, n_features * 0.6)),
    constrained_layout=True
)
mix_norm = ica.mixing_ / np.abs(ica.mixing_).max(axis=0, keepdims=True)
im = ax.imshow(mix_norm, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(N_COMPONENTS))
ax.set_xticklabels([f"IC{c+1}" for c in range(N_COMPONENTS)], fontsize=8)
ax.set_yticks(range(n_features))
ax.set_yticklabels(labels_short, fontsize=8)
for i in range(n_features):
    for j in range(N_COMPONENTS):
        val = mix_norm[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=6, color="white" if abs(val) > 0.6 else "black")
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Peso normalizado", fontsize=8)
ax.set_title(
    "Matriz de mistura ICA — como cada IC combina as features SHAP\n"
    "(valores normalizados por coluna; vermelho=positivo, azul=negativo)",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "ica_mixing_matrix.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: ica_mixing_matrix.png")

# Curtose ICA vs PCA
fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
x = np.arange(N_COMPONENTS)
w = 0.35
ax.bar(x - w/2, kurtosis_ica,  width=w, color="steelblue",
       alpha=0.85, label="ICA")
ax.bar(x + w/2, kurtosis_pca,  width=w, color="darkorange",
       alpha=0.85, label="PCA")
ax.set_xticks(x)
ax.set_xticklabels([f"C{c+1}" for c in range(N_COMPONENTS)], fontsize=8)
ax.set_xlabel("Componente", fontsize=9)
ax.set_ylabel("Curtose (excesso)", fontsize=9)
ax.set_title(
    "Curtose por componente — ICA vs PCA\n"
    "Curtose alta = maior não-gaussianidade = melhor separação ICA",
    fontweight="bold", fontsize=9
)
ax.legend(fontsize=8)
ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
ax.grid(axis="y", alpha=0.3)
plt.savefig(OUT_DIR / "ica_vs_pca_kurtosis.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: ica_vs_pca_kurtosis.png")


# =============================================================================
#%% 10) AGREGAR COMPONENTES ICA POR ILHA
# =============================================================================

print("\nAgregando componentes ICA por ilha ...")

id_to_idx   = {int(oid): i for i, oid in enumerate(island_ids)}
shap_ica_isl = np.zeros((n_islands, N_COMPONENTS), dtype="float32")
shap_isl_raw = np.zeros((n_islands, n_features),   dtype="float32")

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_ica_isl[idx] = shap_ica_px[mask_isl].mean(axis=0)
    shap_isl_raw[idx] = shap_vals[mask_isl].mean(axis=0)

print(f"  Agregado para {n_islands:,} ilhas")


# =============================================================================
#%% 11) K-MEANS SOBRE COMPONENTES ICA
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — COMPONENTES ICA")
print("="*65)

km_px  = run_kmeans(shap_ica_px,  "pixel ICA")
km_isl = run_kmeans(shap_ica_isl, "ilha ICA")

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
with rasterio.open(OUT_DIR / "cluster_ica_pixels.tif", "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_ica_pixels.tif")

isl_map   = dict(zip(island_ids.tolist(), (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_ica_islands.tif", "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_ica_islands.tif")


# =============================================================================
#%% 13) CSVs
# =============================================================================

print("\nExportando CSVs ...")

def cluster_stats_csv(labels, shap_raw, k, feat_names, path, extra_df=None):
    """Estatísticas em espaço SHAP original (não ICA) para interpretabilidade."""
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
                  OUT_DIR / "cluster_stats_ica_pixels.csv")
cluster_stats_csv(km_isl["labels"], shap_isl_raw, km_isl["k"],
                  feature_names,
                  OUT_DIR / "cluster_stats_ica_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_ica_pixels/islands.csv")


# =============================================================================
#%% 14) GRÁFICOS DE CLUSTER
# =============================================================================

print("\nGerando gráficos de cluster ...")

plot_elbow_silhouette(km_px,
    f"ICA — Pixel | {N_COMPONENTS} componentes | K={km_px['k']}",
    OUT_DIR / "elbow_silhouette_pixels.png")
plot_elbow_silhouette(km_isl,
    f"ICA — Ilha | {N_COMPONENTS} componentes | K={km_isl['k']}",
    OUT_DIR / "elbow_silhouette_islands.png")

# Radar+barras em espaço SHAP original (mais interpretável que espaço ICA)
plot_radar_barras(
    km_px["labels"],  shap_vals,    km_px["k"],  labels_short,
    f"SHAP por cluster ICA — Pixel | K={km_px['k']}",
    OUT_DIR / "radar_barras_pixels.png")
plot_radar_barras(
    km_isl["labels"], shap_isl_raw, km_isl["k"], labels_short,
    f"SHAP por cluster ICA — Ilha | K={km_isl['k']}",
    OUT_DIR / "radar_barras_islands.png")

# Scatter IC1 × IC2
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_res, proj, scale_label) in zip(axes, [
    (km_px,  shap_ica_px,  "Pixel"),
    (km_isl, shap_ica_isl, "Ilha"),
]):
    k      = km_res["k"]
    labels = km_res["labels"]
    n_plot = min(len(labels), 15_000)
    idx_p  = (rng.choice(len(labels), n_plot, replace=False)
              if len(labels) > n_plot else np.arange(len(labels)))
    for c in range(k):
        mask = labels[idx_p] == c
        ax.scatter(proj[idx_p][mask, 0], proj[idx_p][mask, 1],
                   c=CLUSTER_COLORS[c], s=3, alpha=0.35,
                   linewidths=0, rasterized=True, label=f"Cluster {c+1}")
    ax.set_xlabel("IC1", fontsize=9)
    ax.set_ylabel("IC2", fontsize=9)
    ax.set_title(f"IC1 × IC2 — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.7)
    ax.grid(alpha=0.2)
plt.suptitle(f"Scatter ICA — {N_COMPONENTS} componentes independentes",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "scatter_ica.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Mapa raster
fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, (tif_path, km_res, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_ica_pixels.tif",  km_px,  "Pixel"),
    (OUT_DIR / "cluster_ica_islands.tif", km_isl, "Ilha"),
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
    ax.set_title(f"Clusters ICA — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.axis("off")
plt.suptitle(f"Tipologias UHI via ICA ({N_COMPONENTS} componentes) — São Paulo",
             fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png", dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos todos os gráficos")


# =============================================================================
#%% 15) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08e_ica.py")
print("="*65)
print(f"\n  Modelo           : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP    : {n_features}  (NDMI excluído)")
print(f"  N componentes    : {N_COMPONENTS}")
print(f"\n  Curtose ICA  (média): {kurtosis_ica.mean():.3f}")
print(f"  Curtose PCA  (média): {kurtosis_pca.mean():.3f}")
print(f"  Δ curtose    (média): "
      f"{(kurtosis_ica - kurtosis_pca).mean():+.3f}")
print(f"\n  K-Means pixel    : K={km_px['k']}  "
      f"(silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha     : K={km_isl['k']}  "
      f"(silhouette={km_isl['best_sil']:.4f})")
print(f"\n  Exportados em    : {OUT_DIR}")
print(f"    ica_mixing_matrix.png")
print(f"    ica_vs_pca_kurtosis.png")
print(f"    cluster_ica_pixels.tif  /  cluster_ica_islands.tif")
print(f"    cluster_stats_ica_pixels/islands.csv")
print(f"    elbow_silhouette_pixels/islands.png")
print(f"    radar_barras_pixels/islands.png")
print(f"    scatter_ica.png")
print(f"    mapa_clusters_raster.png")
print("="*65 + "\n")
