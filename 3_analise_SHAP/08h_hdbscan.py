# -*- coding: utf-8 -*-
"""
08h_hdbscan.py — TCC UHI São Paulo
=====================================
HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications
with Noise) sobre os valores SHAP dos pixels UHI e das ilhas de calor.

Diferentemente do K-Means, o HDBSCAN:
  - Não requer especificar K a priori
  - Não assume clusters esféricos nem de tamanho similar
  - Identifica pontos em regiões esparsas como ruído (label = -1)
  - É robusto a outliers e clusters de tamanhos muito diferentes
  - Encontra a estrutura hierárquica de densidade nos dados

O parâmetro principal é min_cluster_size: menor valor → mais clusters
menores; maior valor → menos clusters, mais conservador.

Pipeline:
  1) Carregar modelo RF e produtos do script 07
  2) Calcular SHAP em batches
  3) Remover NDMI
  4) Redução dimensional via UMAP antes do HDBSCAN
     (HDBSCAN sofre com a maldição da dimensionalidade em 10D)
  5) Análise de sensibilidade ao min_cluster_size
  6) HDBSCAN final (pixel e ilha) com o min_cluster_size escolhido
  7) Reportar clusters + pontos de ruído
  8) Exportar TIFs, CSVs e gráficos

Saídas → outputs/3_analise_SHAP/08h_hdbscan/
  hdbscan_sensitivity.png       — n_clusters e % ruído por min_cluster_size
  hdbscan_umap_pixels.png       — scatter UMAP colorido por cluster
  hdbscan_umap_islands.png      — idem para ilhas
  cluster_hdbscan_pixels.tif
  cluster_hdbscan_islands.tif
  cluster_stats_hdbscan_pixels.csv
  cluster_stats_hdbscan_islands.csv
  radar_barras_pixels.png
  radar_barras_islands.png
  mapa_clusters_raster.png
  mapa_clusters_islands.png

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""
#pip install hdbscan umap-learn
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
from sklearn.preprocessing import StandardScaler
import shap

# Verificar disponibilidade de hdbscan e umap
try:
    import hdbscan
except ImportError:
    raise ImportError(
        "hdbscan não instalado. Execute: pip install hdbscan")

try:
    import umap
except ImportError:
    raise ImportError(
        "umap-learn não instalado. Execute: pip install umap-learn")

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08h — HDBSCAN — TCC UHI São Paulo")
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

# UMAP — redução para 2D antes do HDBSCAN
UMAP_N_COMPONENTS = 2
UMAP_N_NEIGHBORS  = 30    # controla escala local vs global
UMAP_MIN_DIST     = 0.0   # 0.0 = clusters mais compactos (melhor para HDBSCAN)

# Análise de sensibilidade — min_cluster_size
# pixel: unidade é pixels; ilha: unidade é ilhas
MCS_GRID_PX  = [50, 100, 200, 500, 1000, 2000]
MCS_GRID_ISL = [5, 10, 15, 20, 30, 40]

# Valores finais (ajustar após ver o gráfico de sensibilidade)
MCS_FINAL_PX  = 200
MCS_FINAL_ISL = 10

MIN_SAMPLES = 5   # controla conservadorismo — menor = mais clusters

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]
NOISE_COLOR = "#cccccc"

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08h_hdbscan"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n  Modelo            : {MODEL_NAME}")
print(f"  Batch size        : {BATCH_SIZE:,}")
print(f"  Drop              : {FEATURE_DROP}")
print(f"  UMAP componentes  : {UMAP_N_COMPONENTS}")
print(f"  MCS pixel grid    : {MCS_GRID_PX}")
print(f"  MCS ilha grid     : {MCS_GRID_ISL}")
print(f"  MCS pixel final   : {MCS_FINAL_PX}")
print(f"  MCS ilha final    : {MCS_FINAL_ISL}")
print(f"  Saída             : {OUT_DIR}")


# =============================================================================
#%% 2) FUNÇÕES AUXILIARES
# =============================================================================

def run_hdbscan(profiles_2d, mcs, label_str):
    """Roda HDBSCAN sobre projeção 2D e reporta clusters."""
    print(f"\n  HDBSCAN [{label_str}]  "
          f"min_cluster_size={mcs}  "
          f"n_obs={len(profiles_2d):,}")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size = mcs,
        min_samples      = MIN_SAMPLES,
        metric           = "euclidean",
        cluster_selection_method = "eom",  # excess of mass
        prediction_data  = True,
    )
    labels     = clusterer.fit_predict(profiles_2d)
    n_clusters = int(labels.max()) + 1
    n_noise    = int((labels == -1).sum())
    pct_noise  = n_noise / len(labels) * 100

    print(f"  Clusters encontrados : {n_clusters}")
    print(f"  Ruído (label=-1)     : {n_noise:,}  ({pct_noise:.1f}%)")

    for c in range(n_clusters):
        n_c = int((labels == c).sum())
        print(f"    Cluster {c+1}: {n_c:,}  ({n_c/len(labels)*100:.1f}%)")

    return labels, clusterer, n_clusters, n_noise


def plot_radar_barras(labels, profiles, k, feat_labels,
                      noise_mask, title, path):
    """Radar + barras — exclui ruído dos perfis mas mostra % ruído no título."""
    valid = ~noise_mask
    if valid.sum() == 0:
        return

    # Recalcular k excluindo ruído
    valid_labels = labels[valid]
    unique_c     = sorted(set(valid_labels.tolist()))
    k_eff        = len(unique_c)
    if k_eff == 0:
        return

    n_feats  = profiles.shape[1]
    mean_abs = np.array([
        np.abs(profiles[valid][valid_labels == c]).mean(axis=0)
        for c in unique_c
    ])
    feat_max = mean_abs.max(axis=0)
    feat_max[feat_max == 0] = 1.0
    norm_p   = mean_abs / feat_max

    prof_signed = np.array([
        profiles[valid][valid_labels == c].mean(axis=0) for c in unique_c
    ])
    feat_order = np.argsort(prof_signed.var(axis=0))

    fig = plt.figure(figsize=(12, max(4.5, 0.38 * n_feats + 2)),
                     constrained_layout=True)
    ax_r = fig.add_subplot(121, polar=True)
    ax_b = fig.add_subplot(122)

    angles  = np.linspace(0, 2*np.pi, n_feats, endpoint=False).tolist()
    angles += angles[:1]

    for ci, c in enumerate(unique_c):
        vals = norm_p[ci].tolist() + norm_p[ci][:1].tolist()
        n_c  = int((valid_labels == c).sum())
        col  = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
        ax_r.plot(angles, vals, color=col,
                  linewidth=1.8, label=f"Cluster {c+1}  ({n_c:,})")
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
    bar_w = 0.75 / k_eff
    for ci, c in enumerate(unique_c):
        offset = (ci - k_eff / 2 + 0.5) * bar_w
        n_c    = int((valid_labels == c).sum())
        col    = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
        ax_b.barh(x + offset, prof_signed[ci][feat_order],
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
pixel_m = abs(orig_transform.a)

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
#%% 8) UMAP — REDUÇÃO DIMENSIONAL
# =============================================================================

print("\n" + "="*65)
print("UMAP — REDUÇÃO DIMENSIONAL")
print("="*65)

# Agregar por ilha antes de qualquer redução
id_to_idx    = {int(oid): i for i, oid in enumerate(island_ids)}
shap_isl_raw = np.zeros((n_islands, n_features), dtype="float32")
for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_isl_raw[idx] = shap_vals[mask_isl].mean(axis=0)

scaler_isl = StandardScaler()
shap_isl_norm = scaler_isl.fit_transform(shap_isl_raw)

# UMAP pixels
print(f"\nAjustando UMAP pixels  "
      f"(n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}) ...")
t0 = time.time()
reducer_px = umap.UMAP(
    n_components = UMAP_N_COMPONENTS,
    n_neighbors  = UMAP_N_NEIGHBORS,
    min_dist     = UMAP_MIN_DIST,
    metric       = "euclidean",
    random_state = SEED,
    verbose      = False,
)
emb_px = reducer_px.fit_transform(shap_norm)   # (n_pixels, 2)
print(f"  UMAP pixel concluído em {time.time()-t0:.1f}s")

# UMAP ilhas
print(f"\nAjustando UMAP ilhas ...")
t0 = time.time()
reducer_isl = umap.UMAP(
    n_components = UMAP_N_COMPONENTS,
    n_neighbors  = min(15, n_islands // 5),
    min_dist     = UMAP_MIN_DIST,
    metric       = "euclidean",
    random_state = SEED,
    verbose      = False,
)
emb_isl = reducer_isl.fit_transform(shap_isl_norm)
print(f"  UMAP ilha concluído em {time.time()-t0:.1f}s")


# =============================================================================
#%% 9) ANÁLISE DE SENSIBILIDADE AO min_cluster_size
# =============================================================================

print("\n" + "="*65)
print("ANÁLISE DE SENSIBILIDADE — min_cluster_size")
print("="*65)

print(f"\n  {'MCS':>6}  {'Clusters':>9}  {'Ruído':>8}  {'% Ruído':>9}")
print("  " + "-"*36)

sens_px = []
for mcs in MCS_GRID_PX:
    clf = hdbscan.HDBSCAN(
        min_cluster_size=mcs, min_samples=MIN_SAMPLES,
        metric="euclidean", cluster_selection_method="eom")
    lbl = clf.fit_predict(emb_px)
    nc  = int(lbl.max()) + 1
    nn  = int((lbl == -1).sum())
    pn  = nn / len(lbl) * 100
    sens_px.append({"mcs": mcs, "n_clusters": nc,
                    "n_noise": nn, "pct_noise": pn})
    print(f"  {mcs:>6}  {nc:>9}  {nn:>8,}  {pn:>8.1f}%")

print(f"\n  {'MCS':>6}  {'Clusters':>9}  {'Ruído':>8}  {'% Ruído':>9}")
print("  " + "-"*36)

sens_isl = []
for mcs in MCS_GRID_ISL:
    clf = hdbscan.HDBSCAN(
        min_cluster_size=mcs, min_samples=min(MIN_SAMPLES, mcs),
        metric="euclidean", cluster_selection_method="eom")
    lbl = clf.fit_predict(emb_isl)
    nc  = int(lbl.max()) + 1
    nn  = int((lbl == -1).sum())
    pn  = nn / len(lbl) * 100
    sens_isl.append({"mcs": mcs, "n_clusters": nc,
                     "n_noise": nn, "pct_noise": pn})
    print(f"  {mcs:>6}  {nc:>9}  {nn:>8,}  {pn:>8.1f}%")

df_spx  = pd.DataFrame(sens_px)
df_sisl = pd.DataFrame(sens_isl)

# Gráfico de sensibilidade
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

for ax, df_s, mcs_final, scale_label, color in [
    (axes[0], df_spx,  MCS_FINAL_PX,  "Pixel", "steelblue"),
    (axes[1], df_sisl, MCS_FINAL_ISL, "Ilha",  "darkorange"),
]:
    ax2 = ax.twinx()
    ax.bar(range(len(df_s)), df_s["n_clusters"],
           color=color, alpha=0.7, label="N clusters")
    ax2.plot(range(len(df_s)), df_s["pct_noise"],
             marker="o", color="red", linewidth=1.8,
             linestyle="--", label="% ruído")

    mcs_list = df_s["mcs"].tolist()
    chosen_i = mcs_list.index(mcs_final) if mcs_final in mcs_list else 0
    ax.axvline(chosen_i, color="black", linestyle=":",
               linewidth=1.2, alpha=0.7,
               label=f"MCS={mcs_final} (escolhido)")

    ax.set_xticks(range(len(df_s)))
    ax.set_xticklabels([str(m) for m in mcs_list], fontsize=8)
    ax.set_xlabel("min_cluster_size", fontsize=9)
    ax.set_ylabel("N° de clusters", fontsize=9, color=color)
    ax2.set_ylabel("% ruído", fontsize=9, color="red")
    ax.tick_params(axis="y", labelcolor=color, labelsize=8)
    ax2.tick_params(axis="y", labelcolor="red", labelsize=8)
    ax.set_title(f"Sensibilidade HDBSCAN — {scale_label}",
                 fontweight="bold", fontsize=9)
    ax.grid(alpha=0.25, axis="y")

    lines  = [ax.patches[0], ax2.lines[0], ax.lines[0]]
    labels_leg = ["N clusters", "% ruído", f"MCS={mcs_final}"]
    ax.legend(lines, labels_leg, fontsize=8, loc="upper right")

plt.suptitle("Sensibilidade ao min_cluster_size — HDBSCAN sobre UMAP",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "hdbscan_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"\n  Salvo: hdbscan_sensitivity.png")


# =============================================================================
#%% 10) HDBSCAN FINAL
# =============================================================================

print("\n" + "="*65)
print("HDBSCAN FINAL")
print("="*65)

labels_px, clf_px, k_px, noise_px = run_hdbscan(
    emb_px, MCS_FINAL_PX, "pixel")

labels_isl, clf_isl, k_isl, noise_isl = run_hdbscan(
    emb_isl, MCS_FINAL_ISL, "ilha")

noise_mask_px  = labels_px  == -1
noise_mask_isl = labels_isl == -1


# =============================================================================
#%% 11) SCATTER UMAP COLORIDO POR CLUSTER
# =============================================================================

print("\nGerando scatter UMAP ...")

def plot_umap_scatter(emb, labels, k, noise_mask, title, path):
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)

    # Ruído em cinza primeiro (fundo)
    if noise_mask.any():
        ax.scatter(emb[noise_mask, 0], emb[noise_mask, 1],
                   c=NOISE_COLOR, s=2, alpha=0.3,
                   linewidths=0, rasterized=True, label=f"Ruído ({noise_mask.sum():,})")

    # Clusters
    unique_c = sorted(set(labels[~noise_mask].tolist()))
    for ci, c in enumerate(unique_c):
        mask = labels == c
        n_c  = int(mask.sum())
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=CLUSTER_COLORS[ci % len(CLUSTER_COLORS)],
                   s=3, alpha=0.5, linewidths=0,
                   rasterized=True, label=f"Cluster {c+1}  ({n_c:,})")

    ax.set_xlabel("UMAP 1", fontsize=9)
    ax.set_ylabel("UMAP 2", fontsize=9)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.8,
              loc="upper right")
    ax.grid(alpha=0.2)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

plot_umap_scatter(
    emb_px, labels_px, k_px, noise_mask_px,
    f"HDBSCAN — Pixel | {k_px} clusters + ruído "
    f"({noise_px/n_uhi_pixels*100:.1f}%)",
    OUT_DIR / "hdbscan_umap_pixels.png")

plot_umap_scatter(
    emb_isl, labels_isl, k_isl, noise_mask_isl,
    f"HDBSCAN — Ilha | {k_isl} clusters + ruído "
    f"({noise_isl/n_islands*100:.1f}%)",
    OUT_DIR / "hdbscan_umap_islands.png")
print("  Salvos: hdbscan_umap_pixels/islands.png")


# =============================================================================
#%% 12) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

# TIF pixel — ruído = 0, clusters = 1, 2, 3...
clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (labels_px + 1).astype("float32")
# label=-1 → 0 no raster (ruído identificável)
with rasterio.open(OUT_DIR / "cluster_hdbscan_pixels.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_hdbscan_pixels.tif  (0=ruído, 1..K=clusters)")

isl_map   = dict(zip(island_ids.tolist(), (labels_isl + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_hdbscan_islands.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_hdbscan_islands.tif")


# =============================================================================
#%% 13) CSVs DE ESTATÍSTICAS
# =============================================================================

print("\nExportando CSVs ...")

def cluster_stats_csv(labels, shap_raw, feat_names, path,
                       extra_df=None):
    unique_c = sorted(set(labels[labels != -1].tolist()))
    rows = []
    # Linha de ruído
    n_noise = int((labels == -1).sum())
    if n_noise > 0:
        row = {"cluster": "ruído", "n": n_noise,
               "pct": round(n_noise / len(labels) * 100, 2)}
        for feat in feat_names:
            row[f"shap_mean_{feat}"] = None
        rows.append(row)
    for c in unique_c:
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

cluster_stats_csv(labels_px, shap_vals, feature_names,
                  OUT_DIR / "cluster_stats_hdbscan_pixels.csv")
cluster_stats_csv(labels_isl, shap_isl_raw, feature_names,
                  OUT_DIR / "cluster_stats_hdbscan_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_hdbscan_pixels/islands.csv")


# =============================================================================
#%% 14) RADAR + BARRAS
# =============================================================================

print("\nGerando gráficos radar + barras ...")

plot_radar_barras(
    labels_px, shap_vals, k_px, labels_short, noise_mask_px,
    f"HDBSCAN — Pixel | {k_px} clusters  "
    f"(ruído={noise_px/n_uhi_pixels*100:.1f}%)",
    OUT_DIR / "radar_barras_pixels.png")

plot_radar_barras(
    labels_isl, shap_isl_raw, k_isl, labels_short, noise_mask_isl,
    f"HDBSCAN — Ilha | {k_isl} clusters  "
    f"(ruído={noise_isl/n_islands*100:.1f}%)",
    OUT_DIR / "radar_barras_islands.png")
print("  Salvos: radar_barras_pixels/islands.png")


# =============================================================================
#%% 15) MAPA RASTER
# =============================================================================

print("\nGerando mapas raster ...")

fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

for ax, (tif_path, labels, k, noise_pct, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_hdbscan_pixels.tif",
     labels_px, k_px, noise_px/n_uhi_pixels*100, "Pixel"),
    (OUT_DIR / "cluster_hdbscan_islands.tif",
     labels_isl, k_isl, noise_isl/n_islands*100, "Ilha"),
]):
    with rasterio.open(tif_path) as src:
        clust_arr = src.read(1).astype("float32")

    img = np.zeros((*clust_arr.shape, 4), dtype="float32")

    # Ruído — valor 0
    mask_noise = (clust_arr == 0) & (clust_arr != NODATA_OUT)
    rgba_noise = plt.matplotlib.colors.to_rgba(NOISE_COLOR)
    for ch, val in enumerate(rgba_noise[:3]):
        img[:, :, ch][mask_noise] = val
    img[:, :, 3][mask_noise] = 0.5

    # Clusters
    patches = [mpatches.Patch(color=NOISE_COLOR,
                              label=f"Ruído ({noise_pct:.1f}%)")]
    for c in range(k):
        mask_c = clust_arr == (c + 1)
        rgba   = plt.matplotlib.colors.to_rgba(
            CLUSTER_COLORS[c % len(CLUSTER_COLORS)])
        for ch, val in enumerate(rgba[:3]):
            img[:, :, ch][mask_c] = val
        img[:, :, 3][mask_c] = 0.85
        patches.append(mpatches.Patch(
            color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
            label=f"Cluster {c+1}"))

    ax.imshow(img, aspect="equal", interpolation="nearest")
    boundary.boundary.plot(ax=ax, edgecolor="black",
                           linewidth=0.8, zorder=5, aspect=None)
    ax.legend(handles=patches, fontsize=8,
              loc="lower right", framealpha=0.85)
    ax.set_title(f"HDBSCAN — {scale_label} | {k} clusters",
                 fontweight="bold", fontsize=9)
    ax.axis("off")

plt.suptitle("Tipologias UHI via HDBSCAN — São Paulo\n"
             "Cinza = ruído (regiões esparsas sem cluster)",
             fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png",
            dpi=200, bbox_inches="tight")
plt.show(); plt.close()

# Mapa de centroides das ilhas
print("\nGerando mapa de centroides ...")

def pixel_to_proj(r, c, tf):
    return float(c*tf.a + tf.c + tf.a/2), float(r*tf.e + tf.f + tf.e/2)

max_sz = float(stats_07["n_px"].max())
fig, ax = plt.subplots(figsize=(7, 7))
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=5)

unique_isl = sorted(set(labels_isl[~noise_mask_isl].tolist()))
legend_patches = []

# Ruído
if noise_mask_isl.any():
    for oid in island_ids[noise_mask_isl]:
        rows_i = uhi_rows[uhi_obj_ids == int(oid)]
        cols_i = uhi_cols[uhi_obj_ids == int(oid)]
        if len(rows_i) == 0:
            continue
        xc, yc = pixel_to_proj(rows_i.mean(), cols_i.mean(), orig_transform)
        n_px   = int(stats_07.loc[stats_07["obj_id"]==oid, "n_px"].iloc[0])
        radius = float(np.sqrt(n_px/max_sz)) * 4_000 * 2
        ax.add_patch(plt.Circle((xc, yc), radius,
                                facecolor=NOISE_COLOR, alpha=0.4,
                                linewidth=0, zorder=6))
    legend_patches.append(mpatches.Patch(
        color=NOISE_COLOR,
        label=f"Ruído ({noise_isl} ilhas)"))

for ci, c in enumerate(unique_isl):
    mask_c   = labels_isl == c
    isl_in_c = island_ids[mask_c]
    col      = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
    for oid in isl_in_c:
        rows_i = uhi_rows[uhi_obj_ids == int(oid)]
        cols_i = uhi_cols[uhi_obj_ids == int(oid)]
        if len(rows_i) == 0:
            continue
        xc, yc = pixel_to_proj(rows_i.mean(), cols_i.mean(), orig_transform)
        n_px   = int(stats_07.loc[stats_07["obj_id"]==oid, "n_px"].iloc[0])
        radius = float(np.sqrt(n_px/max_sz)) * 4_000 * 0.5
        ax.add_patch(plt.Circle((xc, yc), radius,
                                facecolor=col, alpha=0.6,
                                linewidth=0, zorder=7))
    legend_patches.append(mpatches.Patch(
        color=col, label=f"Cluster {c+1}  ({mask_c.sum():,} ilhas)"))

ax.set_aspect("equal"); ax.autoscale_view()
ax.legend(handles=legend_patches, fontsize=8,
          loc="lower right", framealpha=0.85)
ax.set_title(f"HDBSCAN — centroides das ilhas | {k_isl} clusters\n"
             f"Cinza = ruído  |  ∅ ∝ √n_pixels",
             fontweight="bold", fontsize=9)
ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "mapa_clusters_islands.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos: mapa_clusters_raster.png  /  mapa_clusters_islands.png")


# =============================================================================
#%% 16) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08h_hdbscan.py")
print("="*65)
print(f"\n  Modelo            : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP     : {n_features}  (NDMI excluído)")
print(f"  UMAP componentes  : {UMAP_N_COMPONENTS}")
print(f"\n  HDBSCAN pixel     : {k_px} clusters  |  "
      f"ruído={noise_px:,} ({noise_px/n_uhi_pixels*100:.1f}%)")
print(f"  HDBSCAN ilha      : {k_isl} clusters  |  "
      f"ruído={noise_isl:,} ({noise_isl/n_islands*100:.1f}%)")
print(f"\n  Exportados em     : {OUT_DIR}")
print(f"    hdbscan_sensitivity.png")
print(f"    hdbscan_umap_pixels.png  /  hdbscan_umap_islands.png")
print(f"    cluster_hdbscan_pixels.tif  /  cluster_hdbscan_islands.tif")
print(f"    cluster_stats_hdbscan_pixels/islands.csv")
print(f"    radar_barras_pixels/islands.png")
print(f"    mapa_clusters_raster.png  /  mapa_clusters_islands.png")
print("="*65 + "\n")
