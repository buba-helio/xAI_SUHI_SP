# -*- coding: utf-8 -*-
"""
08_shap_by_object.py — TCC UHI São Paulo
==========================================
Cálculo de SHAP para todos os pixels UHI e classificação por tipologia
via K-Means em duas escalas (pixel e ilha). NDMI é excluído do espaço
de clustering (feature redundante, r=0.958 com NDBI no espaço SHAP).
O modelo RF foi treinado com 11 features — NDMI é removido do array
SHAP após o cálculo, antes de qualquer análise.

Saídas → outputs/3_analise_SHAP/08_tipologias/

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
from scipy.stats import pearsonr as _pearsonr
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

MODEL_NAME        = "Actionable_11"
BATCH_SIZE        = 5_000
K_RANGE           = range(3, 9)
NODATA_OUT        = -9999.0
N_ESTIMATORS_SHAP = 200   # reduzido de 500 por restrição de RAM
FEATURE_DROP      = ["NDMI"]   # features excluídas do clustering

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08_tipologias"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo          : {MODEL_NAME}")
print(f"  Batch size      : {BATCH_SIZE:,} pixels")
print(f"  K testados      : {list(K_RANGE)}")
print(f"  Features drop   : {FEATURE_DROP}")
print(f"  Saída           : {OUT_DIR}")


# =============================================================================
#%% 2) FUNÇÕES DE PLOT
# =============================================================================

def plot_elbow_silhouette(km_res, title, path, color="steelblue"):
    """Elbow e Silhouette no mesmo gráfico — eixos duplos."""
    k_vals = km_res["k_vals"]
    best_k = km_res["k"]

    fig, ax1 = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    ax2 = ax1.twinx()

    ax1.plot(k_vals, km_res["inertias"], marker="o",
             color="steelblue", linewidth=1.8, label="Inércia")
    ax1.set_xlabel("K", fontsize=9)
    ax1.set_ylabel("Inércia", fontsize=9, color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue", labelsize=8)
    ax1.set_xticks(k_vals)
    ax1.grid(alpha=0.25)

    ax2.plot(k_vals, km_res["silhouettes"], marker="s",
             color="red", linewidth=1.8, linestyle="--",
             label="Silhouette")
    ax2.axvline(best_k, color="black", linestyle=":",
                linewidth=1.0, alpha=0.6, label=f"K={best_k}")
    ax2.set_ylabel("Silhouette", fontsize=9, color="red")
    ax2.tick_params(axis="y", labelcolor="red", labelsize=8)

    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2,
               fontsize=8, loc="upper right", framealpha=0.8)

    ax1.set_title(title, fontweight="bold", fontsize=9)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


def plot_radar_barras(labels, profiles, k, feat_names, feat_labels,
                      title, path):
    """Radar (esq.) e Barras SHAP (dir.) lado a lado."""
    n_feats = profiles.shape[1]

    # ── Dados comuns ──────────────────────────────────────────────────────────
    mean_abs = np.array([
        np.abs(profiles[labels == c]).mean(axis=0) for c in range(k)
    ])
    feat_max  = mean_abs.max(axis=0)
    feat_max[feat_max == 0] = 1.0
    norm_p    = mean_abs / feat_max

    prof_signed = np.array([
        profiles[labels == c].mean(axis=0) for c in range(k)
    ])
    feat_order = np.argsort(prof_signed.var(axis=0))

    fig = plt.figure(figsize=(12, max(4.5, 0.38 * n_feats + 2)),
                     constrained_layout=True)
    ax_radar = fig.add_subplot(121, polar=True)
    ax_bar   = fig.add_subplot(122)

    # ── Radar ─────────────────────────────────────────────────────────────────
    angles = np.linspace(0, 2*np.pi, n_feats, endpoint=False).tolist()
    angles += angles[:1]

    for c in range(k):
        vals = norm_p[c].tolist() + norm_p[c][:1].tolist()
        n_c  = int((labels == c).sum())
        ax_radar.plot(angles, vals, color=CLUSTER_COLORS[c],
                      linewidth=1.8, label=f"Cluster {c+1}  ({n_c:,})")
        ax_radar.fill(angles, vals, color=CLUSTER_COLORS[c], alpha=0.12)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(feat_labels, fontsize=7.5)
    ax_radar.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_radar.set_yticklabels(["0.25","0.50","0.75","1.00"],
                              fontsize=5.5, color="gray")
    ax_radar.set_ylim(0, 1)
    ax_radar.grid(color="gray", alpha=0.3, linewidth=0.5)
    ax_radar.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12),
                    fontsize=7.5, framealpha=0.8)

    # ── Barras ────────────────────────────────────────────────────────────────
    x     = np.arange(n_feats)
    bar_w = 0.75 / k
    for c in range(k):
        offset = (c - k / 2 + 0.5) * bar_w
        n_c    = int((labels == c).sum())
        ax_bar.barh(x + offset, prof_signed[c][feat_order],
                    height=bar_w * 0.88,
                    color=CLUSTER_COLORS[c], alpha=0.85,
                    label=f"Cluster {c+1}  ({n_c:,})")

    ax_bar.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax_bar.set_yticks(x)
    ax_bar.set_yticklabels([feat_labels[i] for i in feat_order], fontsize=8)
    ax_bar.set_xlabel("SHAP médio (°C)", fontsize=9)
    ax_bar.legend(fontsize=8, framealpha=0.8)
    ax_bar.grid(axis="x", alpha=0.3, linewidth=0.4)

    plt.suptitle(title, fontweight="bold", fontsize=10)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


def run_kmeans(profiles, label_str):
    """Normaliza, roda K-Means para K_RANGE, retorna melhor K e labels."""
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
        if len(profiles) > n_sil:
            idx_sil = rng.choice(len(profiles), n_sil, replace=False)
            sil = float(silhouette_score(
                prof_norm[idx_sil], lbl[idx_sil], random_state=SEED))
        else:
            sil = float(silhouette_score(prof_norm, lbl, random_state=SEED))
        silhouettes.append(sil)
        print(f"    K={k}  inércia={km.inertia_:>12.1f}  "
              f"silhouette={sil:.4f}  ({time.time()-t0:.1f}s)")

    best_k_idx = int(np.argmax(silhouettes))
    best_k     = k_vals[best_k_idx]
    best_sil   = silhouettes[best_k_idx]
    print(f"  → Melhor K={best_k}  (silhouette={best_sil:.4f})")

    km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    labels   = km_final.fit_predict(prof_norm)

    pca     = PCA(n_components=2, random_state=SEED)
    emb_2d  = pca.fit_transform(prof_norm)
    var_exp = pca.explained_variance_ratio_

    return {
        "labels":      labels,
        "k":           best_k,
        "best_sil":    best_sil,
        "silhouettes": silhouettes,
        "inertias":    inertias,
        "k_vals":      k_vals,
        "emb_2d":      emb_2d,
        "var_exp":     var_exp,
        "prof_norm":   prof_norm,
    }


# =============================================================================
#%% 3) CARREGAR MODELO RF
# =============================================================================

print(f"\nCarregando modelo RF ({MODEL_NAME}) ...")
t0 = time.time()

with open(RF_DIR / MODEL_NAME / "rf_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open(RF_DIR / MODEL_NAME / "pixel_arrays.pkl", "rb") as f:
    pa = pickle.load(f)
feature_names_all = pa["feature_names"]   # todas as 11 features (com NDMI)
del pa
gc.collect()

rf_model.estimators_ = rf_model.estimators_[:N_ESTIMATORS_SHAP]
rf_model.n_estimators = N_ESTIMATORS_SHAP

print(f"  Carregado em        : {time.time()-t0:.1f}s")
print(f"  Estimadores (SHAP)  : {rf_model.n_estimators}  "
      f"(reduzido de 500 para economizar RAM)")
print(f"  N features (modelo) : {len(feature_names_all)}")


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

uhi_pixel_mask  = np.isfinite(uhi_ids_raster) & (uhi_ids_raster > 0)
uhi_rows, uhi_cols = np.where(uhi_pixel_mask)
uhi_obj_ids     = uhi_ids_raster[uhi_pixel_mask].astype(int)
n_uhi_pixels    = len(uhi_rows)

stats_07   = pd.read_csv(SHAP_DIR / "uhi_stats.csv")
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
#%% 5) EXTRAIR FEATURES PARA PIXELS UHI (todas, incluindo NDMI para SHAP)
# =============================================================================

print("\nExtraindo features para pixels UHI ...")

n_feat_all = len(feature_names_all)
X_uhi      = np.zeros((n_uhi_pixels, n_feat_all), dtype="float32")

for fi, feat in enumerate(feature_names_all):
    with rasterio.open(RASTER_FILES[feat]) as src:
        raster = src.read(1).astype("float32")
    X_uhi[:, fi] = raster[uhi_rows, uhi_cols]
    del raster
    gc.collect()
    print(f"  [{fi+1:2d}/{n_feat_all}] {feat}")

nan_mask = ~np.isfinite(X_uhi).all(axis=1)
n_nan    = int(nan_mask.sum())
if n_nan > 0:
    print(f"\n  Atenção: {n_nan:,} pixels com NaN — excluídos")
    valid_mask   = ~nan_mask
    X_uhi        = X_uhi[valid_mask]
    uhi_rows     = uhi_rows[valid_mask]
    uhi_cols     = uhi_cols[valid_mask]
    uhi_obj_ids  = uhi_obj_ids[valid_mask]
    n_uhi_pixels = len(uhi_rows)

print(f"\n  X_uhi shape : {X_uhi.shape}")


# =============================================================================
#%% 6) CALCULAR SHAP EM BATCHES (com todas as 11 features)
# =============================================================================

print(f"\nCriando TreeExplainer ...")
t0 = time.time()
explainer  = shap.TreeExplainer(rf_model)
base_value = float(np.array(explainer.expected_value).ravel()[0])
print(f"  TreeExplainer criado em {time.time()-t0:.1f}s")
print(f"  Base value : {base_value:.4f} °C")

del rf_model
gc.collect()

n_batches = int(np.ceil(n_uhi_pixels / BATCH_SIZE))
print(f"\nCalculando SHAP ({n_batches} batches de {BATCH_SIZE:,} pixels) ...")

shap_vals_all   = np.zeros((n_uhi_pixels, n_feat_all), dtype="float32")
times_per_batch = []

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
    print(f"  Batch {i+1:4d}/{n_batches}  "
          f"({(i+1)/n_batches*100:5.1f}%)  "
          f"{elapsed:5.1f}s/batch  "
          f"restante ≈ {remaining/60:.1f} min")
    del sv
    gc.collect()

print(f"\n  SHAP concluído — {n_uhi_pixels:,} pixels")
print(f"  Tempo total    : {sum(times_per_batch)/60:.1f} min")


# =============================================================================
#%% 7) REMOVER NDMI DO ESPAÇO DE ANÁLISE
# =============================================================================

# O modelo foi treinado com 11 features (inclui NDMI).
# NDMI é removido APÓS o cálculo SHAP por ser redundante com NDBI (r=0.958).
# Toda a análise de clustering e visualização usa as 10 features restantes.

drop_indices  = [feature_names_all.index(f) for f in FEATURE_DROP
                 if f in feature_names_all]
keep_indices  = [i for i in range(n_feat_all) if i not in drop_indices]

feature_names = [feature_names_all[i] for i in keep_indices]
labels_short  = [LABELS_PT_SHORT.get(f, f) for f in feature_names]
n_features    = len(feature_names)

shap_vals = shap_vals_all[:, keep_indices]
X_uhi_kpt = X_uhi[:, keep_indices]

print(f"\nFeatures removidas  : {FEATURE_DROP}")
print(f"Features restantes  : {n_features}  →  {feature_names}")


# =============================================================================
#%% 8) SALVAR SHAP PIXEL A PIXEL
# =============================================================================

print("\nSalvando SHAP pixel a pixel ...")

with open(OUT_DIR / "shap_uhi_pixels.pkl", "wb") as f:
    pickle.dump({
        "shap_vals":     shap_vals,
        "X_uhi":         X_uhi_kpt,
        "rows":          uhi_rows,
        "cols":          uhi_cols,
        "obj_ids":       uhi_obj_ids,
        "feature_names": feature_names,
        "base_value":    base_value,
        "model":         MODEL_NAME,
        "features_dropped": FEATURE_DROP,
    }, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"  Salvo: shap_uhi_pixels.pkl  ({shap_vals.nbytes/1e6:.1f} MB)")


# =============================================================================
#%% 9) AGREGAR SHAP POR ILHA
# =============================================================================

print("\nAgregando SHAP por ilha ...")

id_to_idx    = {int(oid): i for i, oid in enumerate(island_ids)}
shap_islands = np.zeros((n_islands, n_features), dtype="float32")
lst_var      = np.zeros(n_islands, dtype="float32")
lst_fi       = feature_names.index("LST") if "LST" in feature_names else None

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_islands[idx] = shap_vals[mask_isl].mean(axis=0)
    if lst_fi is not None:
        lst_var[idx] = float(X_uhi_kpt[mask_isl, lst_fi].var())

with open(OUT_DIR / "shap_uhi_islands.pkl", "wb") as f:
    pickle.dump({
        "shap_islands":     shap_islands,
        "island_ids":       island_ids,
        "lst_var":          lst_var,
        "feature_names":    feature_names,
        "base_value":       base_value,
        "model":            MODEL_NAME,
        "features_dropped": FEATURE_DROP,
        "stats_07":         stats_07,
    }, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"  Perfis agregados para {n_islands:,} ilhas")
print(f"  Salvo: shap_uhi_islands.pkl")


# =============================================================================
#%% 10) CORRELAÇÃO DOS SHAP VALUES
# =============================================================================

print("\nCalculando correlações dos SHAP values ...")

N_SCAT    = min(2_000, n_uhi_pixels)
scat_idx  = rng.choice(n_uhi_pixels, N_SCAT, replace=False)
shap_samp = shap_vals[scat_idx]

r_mat = np.zeros((n_features, n_features))
p_mat = np.ones((n_features, n_features))
for i in range(n_features):
    for j in range(n_features):
        if i != j:
            r, p = _pearsonr(shap_vals[:, i], shap_vals[:, j])
            r_mat[i, j] = r
            p_mat[i, j] = p

print("\n  Pares com |r| > 0.5:")
for i in range(n_features):
    for j in range(i+1, n_features):
        if abs(r_mat[i, j]) > 0.5:
            p   = p_mat[i, j]
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "")
            print(f"    {feature_names[i]} × {feature_names[j]}: "
                  f"r={r_mat[i,j]:.3f}  p={p:.2e}  {sig}")

n_f   = n_features
size  = max(1.1, 12 / n_f)
fig, axes = plt.subplots(n_f, n_f,
                          figsize=(size * n_f, size * n_f),
                          constrained_layout=True)
norm_r = plt.Normalize(vmin=-1, vmax=1)
cmap_r = plt.cm.RdBu_r

for i in range(n_f):
    for j in range(n_f):
        ax = axes[i, j]
        ax.tick_params(labelsize=5, length=2)
        if i == j:
            ax.hist(shap_samp[:, i], bins=20,
                    color="steelblue", alpha=0.7, linewidth=0)
            ax.set_yticks([])
        elif i > j:
            ax.scatter(shap_samp[:, j], shap_samp[:, i],
                       s=1.5, alpha=0.25, color="steelblue",
                       linewidths=0, rasterized=True)
            ax.axhline(0, color="gray", linewidth=0.4, linestyle="--")
            ax.axvline(0, color="gray", linewidth=0.4, linestyle="--")
        else:
            r   = r_mat[i, j]
            p   = p_mat[i, j]
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "")
            bg  = cmap_r(norm_r(r))
            ax.set_facecolor(bg)
            lum  = 0.299*bg[0] + 0.587*bg[1] + 0.114*bg[2]
            tcol = "white" if lum < 0.5 else "black"
            ax.text(0.5, 0.55, f"{r:.2f}{sig}",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=max(5, int(9 * abs(r))),
                    fontweight="bold", color=tcol)
            p_str = f"p={p:.1e}" if p >= 1e-10 else "p<1e-10"
            ax.text(0.5, 0.30, p_str, transform=ax.transAxes,
                    ha="center", va="center", fontsize=5, color=tcol)
            ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(labels_short[i], fontsize=6, labelpad=2)
        if i == n_f - 1:
            ax.set_xlabel(labels_short[j], fontsize=6, labelpad=2)

sm = plt.cm.ScalarMappable(cmap=cmap_r, norm=norm_r)
sm.set_array([])
fig.colorbar(sm, ax=axes[:, -1], fraction=0.04, pad=0.02,
             label="r de Pearson")
plt.suptitle(
    "Correlação dos SHAP values — pixels UHI  (NDMI excluído)\n"
    "Diagonal: histograma  |  Inferior: scatter (n=2.000)  "
    "|  Superior: r + p-valor\n*** p<0.001  ** p<0.01  * p<0.05",
    fontweight="bold", fontsize=9)
plt.savefig(OUT_DIR / "shap_correlation_matrix.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"  Salvo: shap_correlation_matrix.png")


# =============================================================================
#%% 11) PCA + K-MEANS
# =============================================================================

print("\n" + "="*65)
print("PCA + K-MEANS")
print("="*65)

VAR_THRESHOLD = 0.85

def run_pca_kmeans(profiles, label_str):
    print(f"\n  PCA+K-Means [{label_str}] — {len(profiles):,} observações")
    scaler    = StandardScaler()
    prof_norm = scaler.fit_transform(profiles)
    pca_full  = PCA(random_state=SEED)
    pca_full.fit(prof_norm)
    cum_var   = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp    = int(np.searchsorted(cum_var, VAR_THRESHOLD) + 1)
    print(f"  Componentes para {VAR_THRESHOLD*100:.0f}%: {n_comp}")
    for i, (ev, cv) in enumerate(
            zip(pca_full.explained_variance_ratio_, cum_var)):
        marker = " ←" if i == n_comp - 1 else ""
        print(f"    PC{i+1}: {ev*100:.1f}%  (acum={cv*100:.1f}%){marker}")
        if cv >= VAR_THRESHOLD + 0.05:
            break

    pca_red  = PCA(n_components=n_comp, random_state=SEED)
    prof_pca = pca_red.fit_transform(prof_norm)
    k_vals   = list(K_RANGE)
    sils, inertas = [], []
    n_sil = min(20_000, len(profiles))

    for k in k_vals:
        t0  = time.time()
        km  = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        lbl = km.fit_predict(prof_pca)
        inertas.append(float(km.inertia_))
        idx_sil = (rng.choice(len(profiles), n_sil, replace=False)
                   if len(profiles) > n_sil else np.arange(len(profiles)))
        sil = float(silhouette_score(prof_pca[idx_sil], lbl[idx_sil],
                                     random_state=SEED))
        sils.append(sil)
        print(f"    K={k}  silhouette={sil:.4f}  ({time.time()-t0:.1f}s)")

    best_k_idx = int(np.argmax(sils))
    best_k     = k_vals[best_k_idx]
    print(f"  → Melhor K={best_k}  (silhouette={max(sils):.4f})")
    km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    labels   = km_final.fit_predict(prof_pca)
    return {
        "labels": labels, "k": best_k, "best_sil": max(sils),
        "silhouettes": sils, "inertias": inertas, "k_vals": k_vals,
        "emb_2d": prof_pca[:, :2],
        "var_exp": pca_red.explained_variance_ratio_[:2],
        "pca_full": pca_full, "n_comp": n_comp,
    }

km_pca_px  = run_pca_kmeans(shap_vals,    "pixel")
km_pca_isl = run_pca_kmeans(shap_islands, "ilha")


# =============================================================================
#%% 12) PCA ITERATIVA — elbow+silhouette para 1 a N_PCA_MAX componentes
# =============================================================================

print("\n" + "="*65)
print("PCA ITERATIVA — elbow+silhouette por número de componentes")
print("="*65)

N_PCA_MAX = min(10, n_features)

def run_pca_iter(profiles, label_str, n_pca_max):
    """Para cada n_comp de 1 a n_pca_max roda K-Means e registra resultados."""
    scaler    = StandardScaler()
    prof_norm = scaler.fit_transform(profiles)

    # PCA completa uma vez
    pca_full  = PCA(random_state=SEED)
    proj_full = pca_full.fit_transform(prof_norm)  # (n_obs, n_features)

    n_sil  = min(20_000, len(profiles))
    k_vals = list(K_RANGE)
    results = []   # lista de dicts por n_comp

    for n_comp in range(1, n_pca_max + 1):
        proj   = proj_full[:, :n_comp]
        sils, inertas = [], []
        for k in k_vals:
            km  = KMeans(n_clusters=k, random_state=SEED, n_init=10)
            lbl = km.fit_predict(proj)
            inertas.append(float(km.inertia_))
            idx_sil = (rng.choice(len(profiles), n_sil, replace=False)
                       if len(profiles) > n_sil else np.arange(len(profiles)))
            sil = float(silhouette_score(proj[idx_sil], lbl[idx_sil],
                                         random_state=SEED))
            sils.append(sil)
        best_idx = int(np.argmax(sils))
        results.append({
            "n_comp":      n_comp,
            "k_vals":      k_vals,
            "inertias":    inertas,
            "silhouettes": sils,
            "best_k":      k_vals[best_idx],
            "best_sil":    sils[best_idx],
        })
        print(f"  [{label_str}] PC1..{n_comp:2d}  "
              f"best_K={k_vals[best_idx]}  "
              f"silhouette={sils[best_idx]:.4f}")

    return results, pca_full

print(f"\n  Pixels:")
iter_px,  pca_px_full  = run_pca_iter(shap_vals,    "pixel", N_PCA_MAX)
print(f"\n  Ilhas:")
iter_isl, pca_isl_full = run_pca_iter(shap_islands, "ilha",  N_PCA_MAX)

# ── Produto A: grade 2 × N_PCA_MAX (elbow+silhouette por n_comp) ─────────────
print("\nGerando grade iterativa PCA ...")

cell_w, cell_h = 2.8, 2.4
fig, axes = plt.subplots(
    2, N_PCA_MAX,
    figsize=(cell_w * N_PCA_MAX, cell_h * 2),
    constrained_layout=True
)

for row, (iter_res, scale_label, bar_color) in enumerate([
    (iter_px,  "Pixel", "steelblue"),
    (iter_isl, "Ilha",  "darkorange"),
]):
    for col, res in enumerate(iter_res):
        ax1 = axes[row, col]
        ax2 = ax1.twinx()

        ax1.plot(res["k_vals"], res["inertias"],
                 marker="o", color="steelblue",
                 linewidth=1.4, markersize=3)
        ax2.plot(res["k_vals"], res["silhouettes"],
                 marker="s", color="red",
                 linewidth=1.4, linestyle="--", markersize=3)
        ax2.axvline(res["best_k"], color="black",
                    linestyle=":", linewidth=0.9, alpha=0.6)

        ax1.set_xticks(res["k_vals"])
        ax1.tick_params(labelsize=5)
        ax2.tick_params(labelsize=5)
        ax1.grid(alpha=0.2)

        # Título da célula
        n_comp = res["n_comp"]
        ax1.set_title(
            f"PC1{'..'+str(n_comp) if n_comp > 1 else ''}\n"
            f"K={res['best_k']}  s={res['best_sil']:.3f}",
            fontsize=6.5, fontweight="bold", pad=3
        )

        # Rótulos apenas nas bordas
        if col == 0:
            ax1.set_ylabel(f"{scale_label}\nInércia",
                           fontsize=6, color="steelblue")
        else:
            ax1.set_yticklabels([])

        if col == N_PCA_MAX - 1:
            ax2.set_ylabel("Silhouette", fontsize=6, color="red")
        else:
            ax2.set_yticklabels([])

        if row == 1:
            ax1.set_xlabel("K", fontsize=6)

plt.suptitle(
    "PCA iterativa — Elbow (azul) e Silhouette (vermelho) por número de componentes\n"
    "Linha superior: pixel  |  Linha inferior: ilha  |  "
    "Linha pontilhada = K escolhido",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "pca_iterativa_grade.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"  Salvo: pca_iterativa_grade.png")

# ── Produto B: gráfico resumo — melhor silhouette e K por n_comp ──────────────
print("Gerando gráficos resumo PCA iterativa ...")

for iter_res, scale_label, color in [
    (iter_px,  "pixel", "steelblue"),
    (iter_isl, "ilha",  "darkorange"),
]:
    n_comps   = [r["n_comp"]   for r in iter_res]
    best_sils = [r["best_sil"] for r in iter_res]
    best_ks   = [r["best_k"]   for r in iter_res]

    fig, ax1 = plt.subplots(figsize=(6, 3.8), constrained_layout=True)
    ax2 = ax1.twinx()

    ax1.plot(n_comps, best_sils, marker="o", color=color,
             linewidth=2.0, label="Melhor silhouette")
    ax1.set_xlabel("Número de componentes PCA", fontsize=9)
    ax1.set_ylabel("Melhor silhouette", fontsize=9, color=color)
    ax1.tick_params(axis="y", labelcolor=color, labelsize=8)
    ax1.set_xticks(n_comps)
    ax1.grid(alpha=0.3)
    ax1.set_ylim(bottom=0)

    ax2.step(n_comps, best_ks, where="mid", color="black",
             linewidth=1.5, linestyle="--", label="K escolhido")
    ax2.set_ylabel("K escolhido", fontsize=9)
    ax2.set_yticks(list(K_RANGE))
    ax2.tick_params(labelsize=8)
    ax2.set_ylim(min(K_RANGE) - 0.5, max(K_RANGE) + 0.5)

    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2,
               fontsize=8, loc="lower right", framealpha=0.85)

    plt.title(
        f"PCA iterativa — {scale_label}\n"
        f"Melhor silhouette (eixo esq.) e K escolhido (eixo dir.) "
        f"por número de componentes",
        fontweight="bold", fontsize=9
    )
    fname = f"pca_iterativa_resumo_{scale_label}.png"
    plt.savefig(OUT_DIR / fname, dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"  Salvo: {fname}")

print("\nGerando gráficos PCA+K-Means ...")

# Scree plots
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
for ax, (km_pca, label, color) in zip(axes, [
    (km_pca_px,  "Pixel",  "steelblue"),
    (km_pca_isl, "Ilha",   "darkorange"),
]):
    pca_f  = km_pca["pca_full"]
    ev     = pca_f.explained_variance_ratio_ * 100
    cum_ev = np.cumsum(ev)
    n_show = min(n_features, 11)
    x      = np.arange(1, n_show + 1)
    ax.bar(x, ev[:n_show], color=color, alpha=0.7)
    ax2 = ax.twinx()
    ax2.plot(x, cum_ev[:n_show], color="black", marker="o",
             markersize=4, linewidth=1.5)
    ax2.axhline(VAR_THRESHOLD * 100, color="red", linestyle="--",
                linewidth=0.9, alpha=0.7)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Variância acumulada (%)", fontsize=8)
    ax2.tick_params(labelsize=7)
    ax.set_xlabel("Componente principal", fontsize=8)
    ax.set_ylabel("Variância explicada (%)", fontsize=8)
    ax.set_title(f"Scree plot — {label}", fontweight="bold", fontsize=9)
    ax.set_xticks(x); ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3, axis="y")
plt.suptitle("Variância explicada pela PCA dos SHAP values",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "pca_scree.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Loadings
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_pca, label) in zip(axes, [
    (km_pca_px, "Pixel"), (km_pca_isl, "Ilha")
]):
    loadings = km_pca["pca_full"].components_[:2].T
    ve       = km_pca["pca_full"].explained_variance_ratio_
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
    for i, (feat, ls) in enumerate(zip(labels_short, loadings)):
        ax.annotate("", xy=(ls[0], ls[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="steelblue", lw=1.3))
        ax.text(ls[0]*1.08, ls[1]*1.08, feat, fontsize=7.5,
                ha="center", va="center")
    ax.set_xlabel(f"PC1 ({ve[0]*100:.1f}%)", fontsize=9)
    ax.set_ylabel(f"PC2 ({ve[1]*100:.1f}%)", fontsize=9)
    ax.set_title(f"Loadings PC1×PC2 — {label}", fontweight="bold", fontsize=9)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.grid(alpha=0.2)
plt.suptitle("Loadings PCA — agrupamento das features nos eixos principais",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "pca_loadings.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Elbow+Silhouette PCA
plot_elbow_silhouette(
    km_pca_px, f"PCA+K-Means — Pixel | K={km_pca_px['k']}",
    OUT_DIR / "elbow_silhouette_pca_pixels.png")
plot_elbow_silhouette(
    km_pca_isl, f"PCA+K-Means — Ilha | K={km_pca_isl['k']}",
    OUT_DIR / "elbow_silhouette_pca_islands.png")

# Radar+Barras PCA
plot_radar_barras(
    km_pca_px["labels"], shap_vals, km_pca_px["k"],
    feature_names, labels_short,
    f"Tipologias PCA+K-Means — Pixel | K={km_pca_px['k']}",
    OUT_DIR / "radar_barras_pca_pixels.png")
plot_radar_barras(
    km_pca_isl["labels"], shap_islands, km_pca_isl["k"],
    feature_names, labels_short,
    f"Tipologias PCA+K-Means — Ilha | K={km_pca_isl['k']}",
    OUT_DIR / "radar_barras_pca_islands.png")
print("  Salvos: gráficos PCA+K-Means")


# =============================================================================
#%% 13) K-MEANS DIRETO
# =============================================================================

print("\n" + "="*65)
print("K-MEANS DIRETO — SHAP sem PCA")
print("="*65)

km_px  = run_kmeans(shap_vals,    "pixel")
km_isl = run_kmeans(shap_islands, "ilha")

for c in range(km_px["k"]):
    n_c = int((km_px["labels"] == c).sum())
    print(f"  [pixel] Cluster {c+1}: {n_c:,}  ({n_c/n_uhi_pixels*100:.1f}%)")
for c in range(km_isl["k"]):
    n_c = int((km_isl["labels"] == c).sum())
    print(f"  [ilha]  Cluster {c+1}: {n_c:,}  ({n_c/n_islands*100:.1f}%)")


# =============================================================================
#%% 14) EXPORTAR TIFs DE CLUSTER
# =============================================================================

print("\nExportando TIFs de cluster ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (km_px["labels"] + 1).astype("float32")
with rasterio.open(OUT_DIR / "uhi_cluster_pixels.tif", "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: uhi_cluster_pixels.tif")

isl_cluster_map = dict(zip(island_ids.tolist(),
                            (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_cluster_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "uhi_cluster_islands.tif", "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: uhi_cluster_islands.tif")


# =============================================================================
#%% 15) CSVs DE ESTATÍSTICAS POR CLUSTER
# =============================================================================

print("\nExportando CSVs ...")

def cluster_stats_csv(labels, profiles, k, path, extra_df=None):
    rows = []
    for c in range(k):
        mask_c = labels == c
        n_c    = int(mask_c.sum())
        row    = {"cluster": c+1, "n": n_c,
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

cluster_stats_csv(km_px["labels"],  shap_vals, km_px["k"],
                  OUT_DIR / "cluster_stats_pixels.csv")
cluster_stats_csv(km_isl["labels"], shap_islands, km_isl["k"],
                  OUT_DIR / "cluster_stats_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_pixels.csv  /  cluster_stats_islands.csv")


# =============================================================================
#%% 16) ELBOW + SILHOUETTE (K-Means direto)
# =============================================================================

print("\nGerando gráficos elbow + silhouette ...")

plot_elbow_silhouette(km_px,
    f"K-Means direto — Pixel | K={km_px['k']}",
    OUT_DIR / "elbow_silhouette_pixels.png")
plot_elbow_silhouette(km_isl,
    f"K-Means direto — Ilha | K={km_isl['k']}",
    OUT_DIR / "elbow_silhouette_islands.png")
print("  Salvos: elbow_silhouette_pixels/islands.png")


# =============================================================================
#%% 17) RADAR + BARRAS (K-Means direto)
# =============================================================================

print("\nGerando gráficos radar + barras ...")

plot_radar_barras(
    km_px["labels"], shap_vals, km_px["k"],
    feature_names, labels_short,
    f"Tipologias K-Means direto — Pixel | K={km_px['k']}",
    OUT_DIR / "radar_barras_pixels.png")
plot_radar_barras(
    km_isl["labels"], shap_islands, km_isl["k"],
    feature_names, labels_short,
    f"Tipologias K-Means direto — Ilha | K={km_isl['k']}",
    OUT_DIR / "radar_barras_islands.png")
print("  Salvos: radar_barras_pixels/islands.png")


# =============================================================================
#%% 18) SHAP — IMPORTÂNCIA GLOBAL E BEESWARM
# =============================================================================

print("\nGerando gráficos SHAP globais ...")

mean_abs_shap  = np.abs(shap_vals).mean(axis=0)
feat_order_imp = np.argsort(mean_abs_shap)

fig, ax = plt.subplots(figsize=(6, max(3.5, 0.38 * n_features)),
                       constrained_layout=True)
ax.barh(range(n_features), mean_abs_shap[feat_order_imp],
        color="steelblue", alpha=0.85)
ax.set_yticks(range(n_features))
ax.set_yticklabels([labels_short[i] for i in feat_order_imp], fontsize=9)
ax.set_xlabel("mean(|SHAP|) em °C", fontsize=9)
ax.set_title(f"Importância SHAP global — pixels UHI\n{MODEL_NAME}",
             fontweight="bold", fontsize=9)
ax.grid(axis="x", alpha=0.3, linewidth=0.4)
plt.savefig(OUT_DIR / "shap_importance_uhi.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

N_BEESWARM = min(5_000, n_uhi_pixels)
bees_idx   = rng.choice(n_uhi_pixels, N_BEESWARM, replace=False)

fig, ax = plt.subplots(figsize=(7, max(4, 0.45 * n_features)),
                       constrained_layout=True)
for yi, fi in enumerate(feat_order_imp):
    sv     = shap_vals[bees_idx, fi]
    fv     = X_uhi_kpt[bees_idx, fi]
    fmin   = np.nanpercentile(fv, 1)
    fmax   = np.nanpercentile(fv, 99)
    nfv    = np.clip((fv - fmin) / (fmax - fmin + 1e-9), 0, 1)
    colors = plt.cm.RdYlBu_r(nfv)
    jitter = rng.uniform(-0.3, 0.3, size=len(sv))
    ax.scatter(sv, yi + jitter, c=colors, s=3, alpha=0.4,
               linewidths=0, rasterized=True)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_yticks(range(n_features))
ax.set_yticklabels([labels_short[i] for i in feat_order_imp], fontsize=9)
ax.set_xlabel("Valor SHAP (°C)", fontsize=9)
ax.set_title(f"Beeswarm SHAP — pixels UHI  (amostra={N_BEESWARM:,})\n"
             f"cor = valor da feature (azul=baixo, vermelho=alto)",
             fontweight="bold", fontsize=9)
ax.grid(axis="x", alpha=0.25, linewidth=0.4)
sm_b = plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(0, 1))
sm_b.set_array([])
cbar = fig.colorbar(sm_b, ax=ax, fraction=0.025, pad=0.02)
cbar.set_label("Valor feature\n(normalizado)", fontsize=7)
cbar.set_ticks([0, 1]); cbar.set_ticklabels(["baixo", "alto"], fontsize=7)
plt.savefig(OUT_DIR / "shap_beeswarm_uhi.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos: shap_importance_uhi.png  /  shap_beeswarm_uhi.png")


# =============================================================================
#%% 19) SCATTER PCA
# =============================================================================

print("\nGerando scatter PCA ...")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_res, profiles, scale_label) in zip(axes, [
    (km_px,  shap_vals,    "Pixel"),
    (km_isl, shap_islands, "Ilha"),
]):
    k      = km_res["k"]
    labels = km_res["labels"]
    emb    = km_res["emb_2d"]
    ve     = km_res["var_exp"]
    n_plot = min(len(labels), 15_000)
    idx_p  = (rng.choice(len(labels), n_plot, replace=False)
              if len(labels) > n_plot else np.arange(len(labels)))
    for c in range(k):
        mask = labels[idx_p] == c
        ax.scatter(emb[idx_p][mask, 0], emb[idx_p][mask, 1],
                   c=CLUSTER_COLORS[c], s=3, alpha=0.35,
                   linewidths=0, rasterized=True, label=f"Cluster {c+1}")
    ax.set_xlabel(f"PC1 ({ve[0]*100:.1f}%)", fontsize=9)
    ax.set_ylabel(f"PC2 ({ve[1]*100:.1f}%)", fontsize=9)
    ax.set_title(f"PCA SHAP — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.7)
    ax.grid(alpha=0.2)
plt.suptitle("Scatter PCA dos SHAP values — tipologias UHI",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "scatter_pca.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: scatter_pca.png")


# =============================================================================
#%% 20) MAPA RASTER — pixels e ilhas coloridos por cluster
# =============================================================================

print("\nGerando mapas raster de clusters ...")

fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, (tif_path, km_res, scale_label) in zip(axes, [
    (OUT_DIR / "uhi_cluster_pixels.tif",  km_px,  "Pixel"),
    (OUT_DIR / "uhi_cluster_islands.tif", km_isl, "Ilha"),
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
    ax.set_title(f"Clusters UHI — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.axis("off")
plt.suptitle("Tipologias de Ilhas de Calor Urbanas — São Paulo",
             fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png",
            dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: mapa_clusters_raster.png")


# =============================================================================
#%% 21) MAPA DE CENTROIDES DAS ILHAS
# =============================================================================

print("\nGerando mapa de centroides ...")

def pixel_to_proj(r, c, tf):
    return float(c*tf.a + tf.c + tf.a/2), float(r*tf.e + tf.f + tf.e/2)

MAX_RADIUS_M = 4_000
max_sz       = float(stats_07["n_px"].max())

fig, ax = plt.subplots(figsize=(7, 7))
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=5)
legend_patches = []
for c in range(km_isl["k"]):
    mask_c   = km_isl["labels"] == c
    isl_in_c = island_ids[mask_c]
    for oid in isl_in_c:
        rows_isl = uhi_rows[uhi_obj_ids == int(oid)]
        cols_isl = uhi_cols[uhi_obj_ids == int(oid)]
        if len(rows_isl) == 0:
            continue
        xc, yc = pixel_to_proj(rows_isl.mean(), cols_isl.mean(), orig_transform)
        n_px   = int(stats_07.loc[stats_07["obj_id"] == oid, "n_px"].iloc[0])
        radius = float(np.sqrt(n_px / max_sz)) * MAX_RADIUS_M * 0.3
        circle = plt.Circle((xc, yc), radius,
                             facecolor=CLUSTER_COLORS[c], alpha=0.55,
                             linewidth=0.3, edgecolor="white", zorder=6)
        ax.add_patch(circle)
    legend_patches.append(mpatches.Patch(
        color=CLUSTER_COLORS[c],
        label=f"Cluster {c+1}  ({mask_c.sum():,} ilhas)"))

ax.set_aspect("equal")
ax.autoscale_view()
ax.legend(handles=legend_patches, fontsize=8,
          loc="lower right", framealpha=0.85)
ax.set_title(f"Tipologias UHI — escala de ilha | K={km_isl['k']}\n"
             f"Centroides (∅ ∝ √n_pixels)",
             fontweight="bold", fontsize=9)
ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "mapa_clusters_islands.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: mapa_clusters_islands.png")


# =============================================================================
#%% 22) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08_shap_by_object.py")
print("="*65)
print(f"\n  Modelo           : {MODEL_NAME}")
print(f"  Estimadores      : {N_ESTIMATORS_SHAP}  (de 500 — restrição de RAM)")
print(f"  Features drop    : {FEATURE_DROP}  (r=0.958 com NDBI)")
print(f"  Features usadas  : {n_features}  →  {feature_names}")
print(f"  Pixels UHI       : {n_uhi_pixels:,}")
print(f"  Ilhas UHI        : {n_islands:,}")
print(f"\n  K-Means pixel    : K={km_px['k']}  "
      f"(silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha     : K={km_isl['k']}  "
      f"(silhouette={km_isl['best_sil']:.4f})")
print(f"  PCA+KM pixel     : K={km_pca_px['k']}  "
      f"(silhouette={km_pca_px['best_sil']:.4f})")
print(f"  PCA+KM ilha      : K={km_pca_isl['k']}  "
      f"(silhouette={km_pca_isl['best_sil']:.4f})")
print(f"\n  Exportados em    : {OUT_DIR}")
print(f"    shap_uhi_pixels.pkl  /  shap_uhi_islands.pkl")
print(f"    uhi_cluster_pixels.tif  /  uhi_cluster_islands.tif")
print(f"    cluster_stats_pixels.csv  /  cluster_stats_islands.csv")
print(f"    shap_correlation_matrix.png")
print(f"    pca_scree.png  /  pca_loadings.png")
print(f"    elbow_silhouette_pca_pixels/islands.png")
print(f"    radar_barras_pca_pixels/islands.png")
print(f"    pca_iterativa_grade.png")
print(f"    pca_iterativa_resumo_pixel.png  /  pca_iterativa_resumo_ilha.png")
print(f"    elbow_silhouette_pixels/islands.png")
print(f"    radar_barras_pixels/islands.png")
print(f"    shap_importance_uhi.png  /  shap_beeswarm_uhi.png")
print(f"    scatter_pca.png")
print(f"    mapa_clusters_raster.png  /  mapa_clusters_islands.png")
print("="*65 + "\n")

# =============================================================================
#%% 23) SELEÇÃO FINAL DO MODELO + VISUALIZAÇÕES
# =============================================================================

print("\n" + "="*65)
print("23) SELEÇÃO FINAL DO MODELO")
print("="*65)

# ==========================
# 🔧 ESCOLHAS DO USUÁRIO
# ==========================
USE_SCALE        = "island"   # "pixel" ou "island"
USE_PCA          = True
N_COMP_CHOICE    = 4
K_CHOICE         = 6

print(f"\nConfiguração:")
print(f"  Escala       : {USE_SCALE}")
print(f"  PCA          : {USE_PCA}")
print(f"  Componentes  : {N_COMP_CHOICE}")
print(f"  K            : {K_CHOICE}")

# ==========================
# 📦 DADOS
# ==========================
profiles = shap_vals if USE_SCALE == "pixel" else shap_islands

# ==========================
# 🔄 NORMALIZAÇÃO
# ==========================
scaler = StandardScaler()
prof_norm = scaler.fit_transform(profiles)

# ==========================
# 🔻 PCA
# ==========================
if USE_PCA:
    pca = PCA(n_components=N_COMP_CHOICE, random_state=SEED)
    X_model = pca.fit_transform(prof_norm)
    emb_2d  = X_model[:, :2]
else:
    X_model = prof_norm
    emb_2d  = PCA(n_components=2, random_state=SEED).fit_transform(prof_norm)

# ==========================
# 🤖 K-MEANS FINAL
# ==========================
kmeans = KMeans(n_clusters=K_CHOICE, random_state=SEED, n_init=20)
labels_final = kmeans.fit_predict(X_model)

# ==========================
# 📉 ELBOW + SILHOUETTE
# ==========================
k_vals = list(K_RANGE)
inertias, sils = [], []

for k in k_vals:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    lbl = km.fit_predict(X_model)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X_model, lbl))

plot_elbow_silhouette(
    {"k_vals": k_vals, "inertias": inertias,
     "silhouettes": sils, "k": K_CHOICE},
    f"Modelo final — K={K_CHOICE}",
    OUT_DIR / "final_elbow.png"
)

# =============================================================================
# 📊 SHAP — IMPORTÂNCIA + BEESWARM
# =============================================================================

mean_abs = np.abs(profiles).mean(axis=0)
order = np.argsort(mean_abs)

plt.figure(figsize=(6, max(3, 0.4 * n_features)))
plt.barh(range(n_features), mean_abs[order])
plt.yticks(range(n_features), [labels_short[i] for i in order])
plt.title("Importância SHAP — modelo final")
plt.grid(axis="x", alpha=0.3)
plt.show()

N_SAMPLE = min(5000, len(profiles))
idx = np.random.choice(len(profiles), N_SAMPLE, replace=False)

plt.figure(figsize=(7, max(4, 0.45 * n_features)))
for i, fi in enumerate(order):
    vals = profiles[idx, fi]
    jitter = np.random.uniform(-0.3, 0.3, size=len(vals))
    plt.scatter(vals, i + jitter, s=3, alpha=0.4)

plt.yticks(range(n_features), [labels_short[i] for i in order])
plt.axvline(0, linestyle="--")
plt.title("SHAP Beeswarm")
plt.show()

# =============================================================================
# 🕸️ RADAR POR CLUSTER
# =============================================================================

fig = plt.figure(figsize=(4 * K_CHOICE, 4))
angles = np.linspace(0, 2*np.pi, n_features, endpoint=False).tolist()
angles += angles[:1]

for c in range(K_CHOICE):
    ax = fig.add_subplot(1, K_CHOICE, c+1, polar=True)

    prof = profiles[labels_final == c].mean(axis=0)
    prof = prof / (np.max(np.abs(prof)) + 1e-9)

    vals = prof.tolist() + prof[:1].tolist()

    ax.plot(angles, vals)
    ax.fill(angles, vals, alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_short, fontsize=7)
    ax.set_title(f"Cluster {c+1}")

plt.suptitle("Radar por cluster")
plt.show()

# =============================================================================
# 📍 SCATTER PCA + CENTROIDES
# =============================================================================

fig, ax = plt.subplots(figsize=(7, 6))
colors = CLUSTER_COLORS[:K_CHOICE]

legend_elements = []

for c in range(K_CHOICE):
    mask = labels_final == c
    n_c = int(mask.sum())

    ax.scatter(
        emb_2d[mask, 0],
        emb_2d[mask, 1],
        s=5,
        alpha=0.35,
        color=colors[c],
    )

    legend_elements.append(
        mpatches.Patch(color=colors[c],
                       label=f"Cluster {c+1} ({n_c:,})")
    )

# centroides
centroids_model = kmeans.cluster_centers_

if USE_PCA:
    centroids_2d = centroids_model[:, :2]
else:
    centroids_2d = PCA(n_components=2, random_state=SEED).fit_transform(centroids_model)

for c in range(K_CHOICE):
    ax.scatter(
        centroids_2d[c, 0],
        centroids_2d[c, 1],
        s=220,
        marker="X",
        facecolor=colors[c],
        edgecolor="black",
        linewidth=1.5,
        zorder=5
    )

    ax.text(
        centroids_2d[c, 0],
        centroids_2d[c, 1],
        f"C{c+1}",
        ha="center",
        va="center",
        weight="bold"
    )

ax.legend(handles=legend_elements, framealpha=0.85)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Scatter PCA com centroides")
ax.grid(alpha=0.2)
plt.show()

# =============================================================================
# 🗺️ MAPA DE CENTROIDES (CORRIGIDO — CORES GARANTIDAS)
# =============================================================================

if USE_SCALE == "island":

    fig, ax = plt.subplots(figsize=(7, 7))
    boundary.boundary.plot(ax=ax, edgecolor="black")

    MAX_RADIUS_M = 4000
    max_sz = float(stats_07["n_px"].max())

    legend_patches = []

    for c in range(K_CHOICE):
        mask_c = labels_final == c
        isl_ids = island_ids[mask_c]
        n_c = int(mask_c.sum())

        for oid in isl_ids:
            rows_isl = uhi_rows[uhi_obj_ids == int(oid)]
            cols_isl = uhi_cols[uhi_obj_ids == int(oid)]

            if len(rows_isl) == 0:
                continue

            xc, yc = pixel_to_proj(rows_isl.mean(), cols_isl.mean(), orig_transform)

            n_px = int(stats_07.loc[
                stats_07["obj_id"] == oid, "n_px"
            ].iloc[0])

            # 🔥 fórmula correta
            radius = float(np.sqrt(n_px / max_sz)) * MAX_RADIUS_M * 0.3

            circle = plt.Circle(
                (xc, yc),
                radius,
                facecolor=colors[c],   # ✅ COR GARANTIDA
                edgecolor="white",
                alpha=0.65,
                linewidth=0.4
            )

            ax.add_patch(circle)

        legend_patches.append(
            mpatches.Patch(
                facecolor=colors[c],
                label=f"Cluster {c+1} ({n_c:,})"
            )
        )

    ax.legend(handles=legend_patches,
              loc="lower right",
              framealpha=0.85)

    ax.set_title("Mapa de centroides UHI — tipologias finais")
    ax.axis("off")
    plt.show()

print("\n✅ Seção 23 finalizada com sucesso")