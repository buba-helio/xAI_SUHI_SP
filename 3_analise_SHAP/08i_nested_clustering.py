# -*- coding: utf-8 -*-
"""
08i_nested_clustering.py — TCC UHI São Paulo
==============================================
Clusterização hierárquica em duas camadas (nested clustering).

Motivação:
  Vol. Construído e NDBI dominam 79.7% dos pixels UHI — um "monopólio
  explicativo" que suprime a variância dos demais drivers e impede
  segmentações granulares. A solução é estratificar antes de clusterizar.

Pipeline:
  Camada 0 — Preparação
    Calcular SHAP para todos os pixels UHI (10 features, sem NDMI)

  Camada 1 — Estratificação por dominância construída
    Para cada pixel: calcular a fração do SHAP total explicada por
    Vol. Construído + NDBI  →  f_constr = (|SHAP_vc| + |SHAP_ndbi|) / Σ|SHAP|
    Grupo A (materialidade construída): f_constr ≥ THRESHOLD
    Grupo B (superfície e contexto)   : f_constr <  THRESHOLD

  Camada 2 — Sub-clusterização dentro de cada grupo
    Grupo A: K-Means sobre as 8 features RESTANTES
             (excluindo Vol. Construído e NDBI do espaço de clustering)
             → revela "como o concreto dói diferente"
    Grupo B: K-Means sobre todas as 10 features
             → revela drivers alternativos

  Resultados:
    Tipologia final = {A1, A2, ..., Ak_A,  B1, B2, ..., Bk_B}
    Cada tipo tem perfil SHAP completo (10 features) + interpretação

Saídas → outputs/3_analise_SHAP/08i_nested/
  estratificacao_stats.csv
  threshold_sensitivity.png
  elbow_silhouette_grupoA.png
  elbow_silhouette_grupoB.png
  radar_barras_grupoA.png
  radar_barras_grupoB.png
  cluster_nested_pixels.tif   — A1..Ak + B1..Bk (label único por pixel)
  cluster_nested_islands.tif  — idem agregado por ilha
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
print("08i — NESTED CLUSTERING — TCC UHI São Paulo")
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

# Features de materialidade construída — usadas para estratificação
CONSTR_FEATURES   = ["GHSL_BuiltUpVolume", "NDBI"]

# Threshold de dominância construída
# f_constr = (|SHAP_vc| + |SHAP_ndbi|) / Σ|SHAP_i|
# Grupo A se f_constr >= THRESHOLD
THRESHOLD = 0.40   # 40% do SHAP total atribuído a Vol.Constr + NDBI

# Grades de threshold para análise de sensibilidade
THRESH_GRID = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# K para cada grupo (começando em 2)
K_RANGE_A = range(2, 9)   # sub-clusters do Grupo A (materialidade)
K_RANGE_B = range(2, 9)   # sub-clusters do Grupo B (superfície/contexto)

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08i_nested"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta — Grupo A em tons quentes, Grupo B em tons frios
COLORS_A = ["#d62728", "#ff7f0e", "#e377c2", "#8c564b",
            "#ffbb78", "#f7b6d2", "#ff9896", "#bcbd22"]
COLORS_B = ["#1f77b4", "#2ca02c", "#9467bd", "#17becf",
            "#aec7e8", "#98df8a", "#c5b0d5", "#9edae5"]

print(f"\n  Modelo            : {MODEL_NAME}")
print(f"  Batch size        : {BATCH_SIZE:,}")
print(f"  Features drop     : {FEATURE_DROP}")
print(f"  Features constr.  : {CONSTR_FEATURES}")
print(f"  Threshold         : {THRESHOLD}")
print(f"  K range A         : {list(K_RANGE_A)}")
print(f"  K range B         : {list(K_RANGE_B)}")
print(f"  Saída             : {OUT_DIR}")


# =============================================================================
#%% 2) FUNÇÕES AUXILIARES
# =============================================================================

def run_kmeans_full(profiles, k_range, label_str):
    """K-Means com elbow+silhouette para K em k_range."""
    print(f"\n  K-Means [{label_str}] — {len(profiles):,} observações")
    scaler      = StandardScaler()
    prof_norm   = scaler.fit_transform(profiles)
    k_vals      = list(k_range)
    silhouettes = []
    inertias    = []
    n_sil       = min(20_000, len(profiles))

    for k in k_vals:
        if len(profiles) < k + 1:
            print(f"    K={k}  — amostra insuficiente, pulando")
            silhouettes.append(0.0)
            inertias.append(np.inf)
            continue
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
    n_feats = profiles.shape[1]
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
print(f"  {feature_names}")


# =============================================================================
#%% 8) ESTRATIFICAÇÃO — FRAÇÃO DE DOMINÂNCIA CONSTRUÍDA
# =============================================================================

print("\n" + "="*65)
print("ESTRATIFICAÇÃO POR DOMINÂNCIA CONSTRUÍDA")
print("="*65)

# Índices das features de construção no array shap_vals
constr_idx = [feature_names.index(f) for f in CONSTR_FEATURES
              if f in feature_names]
constr_labels = [labels_short[i] for i in constr_idx]

print(f"\n  Features de construção : {CONSTR_FEATURES}")
print(f"  Labels                 : {constr_labels}")
print(f"  Índices                : {constr_idx}")

# f_constr por pixel
abs_shap      = np.abs(shap_vals)
sum_abs_shap  = abs_shap.sum(axis=1)
sum_constr    = abs_shap[:, constr_idx].sum(axis=1)
f_constr      = sum_constr / (sum_abs_shap + 1e-12)

print(f"\n  f_constr (fração construção) — estatísticas:")
print(f"    média   : {f_constr.mean():.3f}")
print(f"    mediana : {np.median(f_constr):.3f}")
print(f"    p25     : {np.percentile(f_constr, 25):.3f}")
print(f"    p75     : {np.percentile(f_constr, 75):.3f}")

# Análise de sensibilidade ao threshold
print(f"\n  Sensibilidade ao threshold:")
print(f"  {'Threshold':>10}  {'Grupo A':>10}  {'% A':>7}  "
      f"{'Grupo B':>10}  {'% B':>7}")
print("  " + "-"*50)

sens_thresh = []
for thr in THRESH_GRID:
    mask_a = f_constr >= thr
    mask_b = ~mask_a
    n_a    = int(mask_a.sum())
    n_b    = int(mask_b.sum())
    sens_thresh.append({
        "threshold": thr,
        "n_grupo_a": n_a, "pct_a": round(n_a/n_uhi_pixels*100, 1),
        "n_grupo_b": n_b, "pct_b": round(n_b/n_uhi_pixels*100, 1),
    })
    marker = "  ←" if abs(thr - THRESHOLD) < 1e-9 else ""
    print(f"  {thr:>10.2f}  {n_a:>10,}  {n_a/n_uhi_pixels*100:>6.1f}%  "
          f"{n_b:>10,}  {n_b/n_uhi_pixels*100:>6.1f}%{marker}")

df_sens = pd.DataFrame(sens_thresh)

# Gráfico de sensibilidade ao threshold
fig, ax1 = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax2 = ax1.twinx()
ax1.plot(df_sens["threshold"], df_sens["pct_a"],
         marker="o", color="#d62728", linewidth=1.8,
         label="Grupo A — materialidade construída")
ax2.plot(df_sens["threshold"], df_sens["pct_b"],
         marker="s", color="#1f77b4", linewidth=1.8,
         linestyle="--", label="Grupo B — superfície e contexto")
ax1.axvline(THRESHOLD, color="black", linestyle=":",
            linewidth=1.2, alpha=0.7,
            label=f"Threshold escolhido ({THRESHOLD})")
ax1.set_xlabel("Threshold f_constr", fontsize=9)
ax1.set_ylabel("% pixels Grupo A", fontsize=9, color="#d62728")
ax2.set_ylabel("% pixels Grupo B", fontsize=9, color="#1f77b4")
ax1.tick_params(axis="y", labelcolor="#d62728", labelsize=8)
ax2.tick_params(axis="y", labelcolor="#1f77b4", labelsize=8)
ax1.set_xticks(THRESH_GRID)
ax1.grid(alpha=0.25)
lines1, labs1 = ax1.get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc="center right")
ax1.set_title(
    f"Sensibilidade ao threshold de dominância construída\n"
    f"f_constr = (|SHAP_VolConstr| + |SHAP_NDBI|) / Σ|SHAP|",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "threshold_sensitivity.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"\n  Salvo: threshold_sensitivity.png")

# Aplicar threshold final
mask_a = f_constr >= THRESHOLD
mask_b = ~mask_a
n_a    = int(mask_a.sum())
n_b    = int(mask_b.sum())

print(f"\n  Threshold final : {THRESHOLD}")
print(f"  Grupo A (materialidade construída) : {n_a:,}  "
      f"({n_a/n_uhi_pixels*100:.1f}%)")
print(f"  Grupo B (superfície e contexto)    : {n_b:,}  "
      f"({n_b/n_uhi_pixels*100:.1f}%)")

# Salvar CSV de estratificação
pd.DataFrame([{
    "threshold": THRESHOLD,
    "n_grupo_a": n_a, "pct_a": round(n_a/n_uhi_pixels*100, 1),
    "n_grupo_b": n_b, "pct_b": round(n_b/n_uhi_pixels*100, 1),
    "constr_features": str(CONSTR_FEATURES),
    "f_constr_mean": round(float(f_constr.mean()), 4),
    "f_constr_median": round(float(np.median(f_constr)), 4),
}]).to_csv(OUT_DIR / "estratificacao_stats.csv", index=False)
print(f"  Salvo: estratificacao_stats.csv")


# =============================================================================
#%% 9) FEATURES PARA CADA GRUPO
# =============================================================================

# Grupo A: clustering sobre as 8 features RESTANTES (sem VolConstr e NDBI)
# → revela como os hotspots de concreto diferem nos drivers secundários
non_constr_idx    = [i for i in range(n_features) if i not in constr_idx]
feat_names_a      = [feature_names[i] for i in non_constr_idx]
labels_short_a    = [labels_short[i]   for i in non_constr_idx]
shap_group_a      = shap_vals[mask_a][:, non_constr_idx]  # sem VC e NDBI
shap_group_a_full = shap_vals[mask_a]                     # completo p/ stats

# Grupo B: clustering sobre todas as 10 features
shap_group_b      = shap_vals[mask_b]
labels_short_b    = labels_short

print(f"\n  Grupo A — features para clustering ({len(feat_names_a)}): "
      f"{feat_names_a}")
print(f"  Grupo B — features para clustering ({n_features}): "
      f"{feature_names}")


# =============================================================================
#%% 10) SUB-CLUSTERIZAÇÃO — GRUPO A
# =============================================================================

print("\n" + "="*65)
print("SUB-CLUSTERIZAÇÃO — GRUPO A (materialidade construída)")
print(f"  {n_a:,} pixels  |  drivers secundários: {feat_names_a}")
print("="*65)

km_a = run_kmeans_full(shap_group_a, K_RANGE_A, "Grupo A")
k_a  = km_a["k"]

for c in range(k_a):
    n_c = int((km_a["labels"] == c).sum())
    print(f"  A{c+1}: {n_c:,} pixels  ({n_c/n_a*100:.1f}% do Grupo A  |  "
          f"{n_c/n_uhi_pixels*100:.1f}% do total UHI)")

plot_elbow_silhouette(
    km_a,
    f"Elbow + Silhouette — Grupo A (K range: {list(K_RANGE_A)[0]}-{list(K_RANGE_A)[-1]})\n"
    f"Sub-clustering sobre features secundárias ({len(feat_names_a)} features)",
    OUT_DIR / "elbow_silhouette_grupoA.png"
)

# Radar+barras do Grupo A — usando features secundárias
plot_radar_barras(
    km_a["labels"], shap_group_a, k_a, labels_short_a,
    COLORS_A,
    f"Grupo A — Sub-clusters | K={k_a}\n"
    f"Perfil SHAP dos drivers secundários (excl. Vol. Constr. e NDBI)",
    OUT_DIR / "radar_barras_grupoA.png"
)


# =============================================================================
#%% 11) SUB-CLUSTERIZAÇÃO — GRUPO B
# =============================================================================

print("\n" + "="*65)
print("SUB-CLUSTERIZAÇÃO — GRUPO B (superfície e contexto)")
print(f"  {n_b:,} pixels  |  todas as {n_features} features")
print("="*65)

km_b = run_kmeans_full(shap_group_b, K_RANGE_B, "Grupo B")
k_b  = km_b["k"]

for c in range(k_b):
    n_c = int((km_b["labels"] == c).sum())
    print(f"  B{c+1}: {n_c:,} pixels  ({n_c/n_b*100:.1f}% do Grupo B  |  "
          f"{n_c/n_uhi_pixels*100:.1f}% do total UHI)")

plot_elbow_silhouette(
    km_b,
    f"Elbow + Silhouette — Grupo B (K range: {list(K_RANGE_B)[0]}-{list(K_RANGE_B)[-1]})\n"
    f"Sub-clustering sobre todas as features ({n_features} features)",
    OUT_DIR / "elbow_silhouette_grupoB.png"
)

plot_radar_barras(
    km_b["labels"], shap_group_b, k_b, labels_short_b,
    COLORS_B,
    f"Grupo B — Sub-clusters | K={k_b}\n"
    f"Perfil SHAP completo (todas as features)",
    OUT_DIR / "radar_barras_grupoB.png"
)


# =============================================================================
#%% 12) MONTAR TIPOLOGIA FINAL — label único por pixel
# =============================================================================

# Label global:
#   Grupo A: labels  0 .. k_a-1   →  A1..Ak_A
#   Grupo B: labels  k_a .. k_a+k_b-1  →  B1..Bk_B
final_labels = np.full(n_uhi_pixels, -1, dtype=int)
final_labels[mask_a] = km_a["labels"]               # 0..k_a-1
final_labels[mask_b] = km_b["labels"] + k_a         # k_a..k_a+k_b-1

k_total = k_a + k_b

# Cores combinadas
colors_all = COLORS_A[:k_a] + COLORS_B[:k_b]

# Nomes dos clusters
cluster_names = [f"A{c+1}" for c in range(k_a)] + \
                [f"B{c+1}" for c in range(k_b)]

print(f"\n  Tipologia final: {k_total} tipos")
for ci, name in enumerate(cluster_names):
    n_c   = int((final_labels == ci).sum())
    grupo = "A" if ci < k_a else "B"
    print(f"    {name}: {n_c:,} pixels  "
          f"({n_c/n_uhi_pixels*100:.1f}%)")


# =============================================================================
#%% 13) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

# TIF pixel — valor = ci+1 (1-indexado)
clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (final_labels + 1).astype("float32")
with rasterio.open(OUT_DIR / "cluster_nested_pixels.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_nested_pixels.tif")

# TIF ilha — cada ilha recebe o cluster mais frequente entre seus pixels
island_cluster_map = {}
for oid in island_ids:
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        island_cluster_map[int(oid)] = 0
        continue
    vals, counts = np.unique(final_labels[mask_isl], return_counts=True)
    island_cluster_map[int(oid)] = int(vals[np.argmax(counts)]) + 1

clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in island_cluster_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_nested_islands.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_nested_islands.tif  (cluster mais freq. por ilha)")


# =============================================================================
#%% 14) CSVs DE ESTATÍSTICAS
# =============================================================================

print("\nExportando CSVs ...")

def nested_stats_csv(final_labels, shap_full, k_total,
                     cluster_names, feat_names, path,
                     island_ids=None, uhi_obj_ids=None,
                     stats_07=None):
    rows = []
    for ci, name in enumerate(cluster_names):
        mask_c = final_labels == ci
        n_c    = int(mask_c.sum())
        grupo  = "A" if ci < k_a else "B"
        row    = {
            "cluster_id":   ci + 1,
            "cluster_name": name,
            "grupo":        grupo,
            "n_pixels":     n_c,
            "pct_pixels":   round(n_c / len(final_labels) * 100, 2),
        }
        for fi, feat in enumerate(feat_names):
            row[f"shap_mean_{feat}"] = round(
                float(shap_full[mask_c, fi].mean()), 5)
        if stats_07 is not None and island_ids is not None:
            isl_clusters = np.array([island_cluster_map.get(int(oid), -1)
                                     for oid in island_ids])
            isl_in_c = island_ids[isl_clusters == ci + 1]
            sub = stats_07[stats_07["obj_id"].isin(isl_in_c)]
            row["n_islands"]     = len(isl_in_c)
            row["area_km2_mean"] = round(float(sub["area_km2"].mean()), 4) \
                                   if len(sub) > 0 else None
            row["lst_mean_c"]    = round(float(sub["lst_mean"].mean()), 3) \
                                   if len(sub) > 0 else None
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

# Estatísticas de pixels
nested_stats_csv(
    final_labels, shap_vals, k_total,
    cluster_names, feature_names,
    OUT_DIR / "cluster_stats_nested_pixels.csv",
    island_ids=island_ids,
    uhi_obj_ids=uhi_obj_ids,
    stats_07=stats_07
)
print("  Salvo: cluster_stats_nested_pixels.csv")

# Estatísticas de ilhas — usando perfil médio de SHAP por ilha
id_to_idx      = {int(oid): i for i, oid in enumerate(island_ids)}
shap_isl_raw   = np.zeros((n_islands, n_features), dtype="float32")
island_labels  = np.array([island_cluster_map.get(int(oid), 0) - 1
                            for oid in island_ids])
for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_isl_raw[idx] = shap_vals[mask_isl].mean(axis=0)

nested_stats_csv(
    island_labels, shap_isl_raw, k_total,
    cluster_names, feature_names,
    OUT_DIR / "cluster_stats_nested_islands.csv",
    island_ids=island_ids,
    uhi_obj_ids=uhi_obj_ids,
    stats_07=stats_07
)
print("  Salvo: cluster_stats_nested_islands.csv")


# =============================================================================
#%% 15) MAPA RASTER — tipologia completa
# =============================================================================

print("\nGerando mapas ...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

for ax, (tif_path, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_nested_pixels.tif",  "Pixel"),
    (OUT_DIR / "cluster_nested_islands.tif", "Ilha"),
]):
    with rasterio.open(tif_path) as src:
        clust_arr = src.read(1).astype("float32")

    img = np.zeros((*clust_arr.shape, 4), dtype="float32")
    patches = []
    for ci, (name, col) in enumerate(zip(cluster_names, colors_all)):
        mask_c = clust_arr == (ci + 1)
        rgba   = plt.matplotlib.colors.to_rgba(col)
        for ch, val in enumerate(rgba[:3]):
            img[:, :, ch][mask_c] = val
        img[:, :, 3][mask_c] = 0.85
        n_c = int(mask_c.sum())
        patches.append(mpatches.Patch(color=col, label=f"{name}  ({n_c:,})"))

    ax.imshow(img, aspect="equal", interpolation="nearest")
    boundary.boundary.plot(ax=ax, edgecolor="black",
                           linewidth=0.8, zorder=5, aspect=None)
    ax.legend(handles=patches, fontsize=7, loc="lower right",
              framealpha=0.9, ncol=2)
    ax.set_title(
        f"Nested Clustering — {scale_label}\n"
        f"Grupo A (tons quentes): {k_a} tipos  |  "
        f"Grupo B (tons frios): {k_b} tipos",
        fontweight="bold", fontsize=9
    )
    ax.axis("off")

plt.suptitle(
    f"Tipologias UHI — Clusterização Hierárquica  |  São Paulo\n"
    f"Threshold f_constr={THRESHOLD}  |  "
    f"Total: {k_total} tipologias  ({k_a} construídas + {k_b} contextuais)",
    fontweight="bold", fontsize=10
)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png", dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: mapa_clusters_raster.png")

# Mapa de centroides das ilhas
def pixel_to_proj(r, c, tf):
    return float(c*tf.a + tf.c + tf.a/2), float(r*tf.e + tf.f + tf.e/2)

max_sz = float(stats_07["n_px"].max())
fig, ax = plt.subplots(figsize=(8, 8))
boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.9, zorder=5)
legend_patches = []

for ci, (name, col) in enumerate(zip(cluster_names, colors_all)):
    isl_clusters = np.array([island_cluster_map.get(int(oid), 0)
                              for oid in island_ids])
    isl_in_c = island_ids[isl_clusters == ci + 1]
    for oid in isl_in_c:
        rows_i = uhi_rows[uhi_obj_ids == int(oid)]
        cols_i = uhi_cols[uhi_obj_ids == int(oid)]
        if len(rows_i) == 0:
            continue
        xc, yc = pixel_to_proj(rows_i.mean(), cols_i.mean(), orig_transform)
        n_px   = int(stats_07.loc[stats_07["obj_id"]==oid, "n_px"].iloc[0])
        radius = float(np.sqrt(n_px/max_sz)) * 4_000 * 2
        ax.add_patch(plt.Circle((xc, yc), radius,
                                facecolor=col, alpha=0.6,
                                linewidth=0, zorder=6))
    legend_patches.append(mpatches.Patch(
        color=col, label=f"{name}  ({len(isl_in_c)} ilhas)"))

ax.set_aspect("equal"); ax.autoscale_view()
ax.legend(handles=legend_patches, fontsize=8,
          loc="lower right", framealpha=0.9, ncol=2)
ax.set_title(
    f"Centroides das ilhas — Nested Clustering\n"
    f"Tons quentes = Grupo A (construído)  |  "
    f"Tons frios = Grupo B (contexto)",
    fontweight="bold", fontsize=9
)
ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "mapa_clusters_islands.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvo: mapa_clusters_islands.png")


# =============================================================================
#%% 16) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08i_nested_clustering.py")
print("="*65)
print(f"\n  Modelo           : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP    : {n_features}  (NDMI excluído)")
print(f"  Threshold        : {THRESHOLD}  "
      f"(f_constr = |SHAP_VC| + |SHAP_NDBI| / Σ|SHAP|)")
print(f"\n  Grupo A (materialidade construída) : {n_a:,}  "
      f"({n_a/n_uhi_pixels*100:.1f}%)")
print(f"    K-Means sobre {len(feat_names_a)} features secundárias  "
      f"→ K={k_a}  (silhouette={km_a['best_sil']:.4f})")
for c in range(k_a):
    n_c = int((km_a["labels"] == c).sum())
    print(f"    A{c+1}: {n_c:,}  ({n_c/n_a*100:.1f}% do Grupo A)")

print(f"\n  Grupo B (superfície e contexto) : {n_b:,}  "
      f"({n_b/n_uhi_pixels*100:.1f}%)")
print(f"    K-Means sobre {n_features} features  "
      f"→ K={k_b}  (silhouette={km_b['best_sil']:.4f})")
for c in range(k_b):
    n_c = int((km_b["labels"] == c).sum())
    print(f"    B{c+1}: {n_c:,}  ({n_c/n_b*100:.1f}% do Grupo B)")

print(f"\n  Tipologia final : {k_total} tipos  "
      f"({k_a} construídos + {k_b} contextuais)")
print(f"\n  Exportados em   : {OUT_DIR}")
print(f"    threshold_sensitivity.png")
print(f"    estratificacao_stats.csv")
print(f"    elbow_silhouette_grupoA/B.png")
print(f"    radar_barras_grupoA/B.png")
print(f"    cluster_nested_pixels.tif  /  cluster_nested_islands.tif")
print(f"    cluster_stats_nested_pixels/islands.csv")
print(f"    mapa_clusters_raster.png  /  mapa_clusters_islands.png")
print("="*65 + "\n")
