# -*- coding: utf-8 -*-
"""
08c_partialling_out.py — TCC UHI São Paulo
============================================
Partialling out do driver dominante dos valores SHAP, seguido de
K-Means sobre os resíduos. Responde à pergunta: "o que diferencia
as ilhas de calor além do driver universal?"

Pipeline:
  1) Carregar modelo RF e produtos do script 07
  2) Extrair features e calcular SHAP em batches
  3) Remover NDMI (redundante, r=0.958 com NDBI)
  4) Identificar o driver dominante global
     (feature com maior mean|SHAP| sobre todos os pixels)
  5) Partialling out: regredir cada SHAP_i sobre SHAP_dominante
     e usar os resíduos — "SHAP limpo do efeito do driver universal"
  6) K-Means sobre resíduos (pixel e ilha)
  7) Exportar TIFs, CSVs e gráficos

Saídas → outputs/3_analise_SHAP/08c_partialling_out/
  shap_residuals_pixels.pkl
  shap_residuals_islands.pkl
  driver_dominante_global.csv
  cluster_residuals_pixels.tif
  cluster_residuals_islands.tif
  cluster_stats_residuals_pixels.csv
  cluster_stats_residuals_islands.csv
  partialling_r2.png          — R² da regressão por feature
  elbow_silhouette_pixels.png
  elbow_silhouette_islands.png
  radar_barras_pixels.png
  radar_barras_islands.png
  scatter_pca_pixels.png
  scatter_pca_islands.png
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score, r2_score
from sklearn.preprocessing import StandardScaler
import shap

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08c — PARTIALLING OUT — TCC UHI São Paulo")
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
K_RANGE           = range(2, 10)
NODATA_OUT        = -9999.0

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08c_partialling_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo     : {MODEL_NAME}")
print(f"  Batch size : {BATCH_SIZE:,}")
print(f"  K range    : {list(K_RANGE)}")
print(f"  Drop       : {FEATURE_DROP}")
print(f"  Saída      : {OUT_DIR}")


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
    ax_b.set_xlabel("Resíduo SHAP médio (°C)", fontsize=9)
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

print(f"\nFeatures após remoção: {n_features}  →  {feature_names}")


# =============================================================================
#%% 8) IDENTIFICAR DRIVER DOMINANTE GLOBAL
# =============================================================================

# Driver dominante global = feature com maior mean(|SHAP|) sobre todos os pixels
mean_abs_global = np.abs(shap_vals).mean(axis=0)
dom_fi          = int(np.argmax(mean_abs_global))
dom_name        = feature_names[dom_fi]
dom_label       = labels_short[dom_fi]

print("\n" + "="*65)
print("DRIVER DOMINANTE GLOBAL")
print("="*65)
print(f"\n  {'Feature':<25}  mean(|SHAP|)")
print("  " + "-"*40)
for fi in np.argsort(mean_abs_global)[::-1]:
    marker = "  ← dominante" if fi == dom_fi else ""
    print(f"  {labels_short[fi]:<25}  "
          f"{mean_abs_global[fi]:.4f}{marker}")

pd.DataFrame({
    "feature":       feature_names,
    "label":         labels_short,
    "mean_abs_shap": mean_abs_global.round(5),
    "is_dominant":   [fi == dom_fi for fi in range(n_features)],
}).sort_values("mean_abs_shap", ascending=False).to_csv(
    OUT_DIR / "driver_dominante_global.csv", index=False)
print(f"\n  Driver dominante: {dom_label}  (índice {dom_fi})")
print(f"  Salvo: driver_dominante_global.csv")


# =============================================================================
#%% 9) PARTIALLING OUT
# =============================================================================

print("\n" + "="*65)
print(f"PARTIALLING OUT — removendo efeito de '{dom_label}'")
print("="*65)

# Para cada feature i ≠ dominante:
#   SHAP_i_resid = SHAP_i - ŷ_i  onde  ŷ_i = β0 + β1 × SHAP_dominante
# O resíduo representa a variação de SHAP_i não explicada pelo driver dominante.

X_dom = shap_vals[:, dom_fi].reshape(-1, 1)   # (n_pixels, 1)
shap_residuals = shap_vals.copy()
r2_scores      = np.zeros(n_features)

print(f"\n  {'Feature':<25}  {'R²':>8}  {'β1':>10}  {'intercepto':>12}")
print("  " + "-"*58)

for fi in range(n_features):
    if fi == dom_fi:
        # O driver dominante em si fica com seu valor original
        r2_scores[fi] = 1.0
        print(f"  {labels_short[fi]:<25}  {'(dominante)':>8}")
        continue
    lr = LinearRegression()
    lr.fit(X_dom, shap_vals[:, fi])
    pred              = lr.predict(X_dom)
    shap_residuals[:, fi] = shap_vals[:, fi] - pred
    r2_scores[fi]    = float(r2_score(shap_vals[:, fi], pred))
    print(f"  {labels_short[fi]:<25}  {r2_scores[fi]:>8.4f}  "
          f"{lr.coef_[0]:>10.4f}  {lr.intercept_:>12.4f}")

# Remover o driver dominante do array de resíduos —
# ele não carrega informação nova após o partialling out
resid_keep    = [fi for fi in range(n_features) if fi != dom_fi]
resid_names   = [feature_names[fi] for fi in resid_keep]
resid_labels  = [labels_short[fi]  for fi in resid_keep]
n_resid       = len(resid_keep)
shap_resid_px = shap_residuals[:, resid_keep]   # (n_pixels, n_features-1)

print(f"\n  Features nos resíduos ({n_resid}): {resid_names}")

# Gráfico de R² por feature
fig, ax = plt.subplots(figsize=(6, max(3, 0.38 * n_features)),
                       constrained_layout=True)
r2_plot = [(labels_short[fi], r2_scores[fi])
           for fi in range(n_features) if fi != dom_fi]
r2_plot.sort(key=lambda x: x[1])
ax.barh([x[0] for x in r2_plot], [x[1] for x in r2_plot],
        color="steelblue", alpha=0.8)
ax.set_xlabel("R² (fração do SHAP explicada pelo driver dominante)", fontsize=9)
ax.set_title(f"Partialling out — R² de cada feature sobre '{dom_label}'\n"
             f"R² alto = muito do SHAP dessa feature é explicado pelo driver dominante",
             fontweight="bold", fontsize=9)
ax.set_xlim(0, 1)
ax.axvline(0.5, color="red", linestyle="--", linewidth=0.9, alpha=0.7)
ax.grid(axis="x", alpha=0.3)
plt.savefig(OUT_DIR / "partialling_r2.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"\n  Salvo: partialling_r2.png")


# =============================================================================
#%% 10) AGREGAR RESÍDUOS POR ILHA
# =============================================================================

print("\nAgregando resíduos por ilha ...")

id_to_idx     = {int(oid): i for i, oid in enumerate(island_ids)}
shap_resid_isl = np.zeros((n_islands, n_resid), dtype="float32")

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_resid_isl[idx] = shap_resid_px[mask_isl].mean(axis=0)

print(f"  Resíduos agregados para {n_islands:,} ilhas")

# Salvar pkls
with open(OUT_DIR / "shap_residuals_pixels.pkl", "wb") as f:
    pickle.dump({
        "shap_residuals": shap_resid_px,
        "rows": uhi_rows, "cols": uhi_cols,
        "obj_ids": uhi_obj_ids,
        "feature_names": resid_names,
        "dominant_feature": dom_name,
        "base_value": base_value,
    }, f, protocol=pickle.HIGHEST_PROTOCOL)

with open(OUT_DIR / "shap_residuals_islands.pkl", "wb") as f:
    pickle.dump({
        "shap_residuals": shap_resid_isl,
        "island_ids": island_ids,
        "feature_names": resid_names,
        "dominant_feature": dom_name,
        "base_value": base_value,
        "stats_07": stats_07,
    }, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"  Salvos: shap_residuals_pixels/islands.pkl")


# =============================================================================
#%% 11) K-MEANS SOBRE RESÍDUOS
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — RESÍDUOS PIXEL")
print("="*65)
km_px = run_kmeans(shap_resid_px, "pixel")

for c in range(km_px["k"]):
    n_c = int((km_px["labels"] == c).sum())
    print(f"  Cluster {c+1}: {n_c:,} pixels  ({n_c/n_uhi_pixels*100:.1f}%)")

print("\n" + "="*65)
print("K-MEANS — RESÍDUOS ILHA")
print("="*65)
km_isl = run_kmeans(shap_resid_isl, "ilha")

for c in range(km_isl["k"]):
    n_c = int((km_isl["labels"] == c).sum())
    print(f"  Cluster {c+1}: {n_c:,} ilhas  ({n_c/n_islands*100:.1f}%)")


# =============================================================================
#%% 12) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (km_px["labels"] + 1).astype("float32")
with rasterio.open(OUT_DIR / "cluster_residuals_pixels.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_residuals_pixels.tif")

isl_map   = dict(zip(island_ids.tolist(), (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_residuals_islands.tif",
                   "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_residuals_islands.tif")


# =============================================================================
#%% 13) CSVs DE ESTATÍSTICAS
# =============================================================================

print("\nExportando CSVs ...")

def cluster_stats_csv(labels, profiles, k, feat_names, path, extra_df=None):
    rows = []
    for c in range(k):
        mask_c = labels == c
        n_c    = int(mask_c.sum())
        row    = {"cluster": c+1, "n": n_c,
                  "pct": round(n_c / len(labels) * 100, 2)}
        for fi, feat in enumerate(feat_names):
            row[f"resid_mean_{feat}"] = round(
                float(profiles[mask_c, fi].mean()), 5)
        if extra_df is not None:
            sub = extra_df[mask_c]
            row["area_km2_mean"]   = round(float(sub["area_km2"].mean()), 4)
            row["lst_mean_c_mean"] = round(float(sub["lst_mean"].mean()), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

cluster_stats_csv(km_px["labels"],  shap_resid_px,  km_px["k"],
                  resid_names,
                  OUT_DIR / "cluster_stats_residuals_pixels.csv")
cluster_stats_csv(km_isl["labels"], shap_resid_isl, km_isl["k"],
                  resid_names,
                  OUT_DIR / "cluster_stats_residuals_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_residuals_pixels/islands.csv")


# =============================================================================
#%% 14) GRÁFICOS
# =============================================================================

print("\nGerando gráficos ...")

# Elbow + Silhouette
plot_elbow_silhouette(km_px,
    f"Resíduos — Pixel | K={km_px['k']}",
    OUT_DIR / "elbow_silhouette_pixels.png")
plot_elbow_silhouette(km_isl,
    f"Resíduos — Ilha | K={km_isl['k']}",
    OUT_DIR / "elbow_silhouette_islands.png")

# Radar + Barras
plot_radar_barras(
    km_px["labels"], shap_resid_px, km_px["k"], resid_labels,
    f"Resíduos SHAP após partialling out de '{dom_label}' — Pixel | K={km_px['k']}",
    OUT_DIR / "radar_barras_pixels.png")
plot_radar_barras(
    km_isl["labels"], shap_resid_isl, km_isl["k"], resid_labels,
    f"Resíduos SHAP após partialling out de '{dom_label}' — Ilha | K={km_isl['k']}",
    OUT_DIR / "radar_barras_islands.png")

# Scatter PCA
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_res, profiles, scale_label) in zip(axes, [
    (km_px,  shap_resid_px,  "Pixel"),
    (km_isl, shap_resid_isl, "Ilha"),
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
    ax.set_title(f"PCA resíduos — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.7)
    ax.grid(alpha=0.2)
plt.suptitle(f"Scatter PCA dos resíduos SHAP  "
             f"(partialling out de '{dom_label}')",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "scatter_pca.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Mapas raster
fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, (tif_path, km_res, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_residuals_pixels.tif",  km_px,  "Pixel"),
    (OUT_DIR / "cluster_residuals_islands.tif", km_isl, "Ilha"),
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
    ax.set_title(f"Clusters resíduos — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.axis("off")
plt.suptitle(f"Tipologias após partialling out de '{dom_label}' — São Paulo",
             fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png",
            dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos todos os gráficos")


# =============================================================================
#%% 15) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08c_partialling_out.py")
print("="*65)
print(f"\n  Modelo           : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  Features SHAP    : {n_features}  (NDMI excluído)")
print(f"  Driver dominante : {dom_label}  "
      f"(mean|SHAP|={mean_abs_global[dom_fi]:.4f} °C)")
print(f"  Features resíduo : {n_resid}  →  {resid_names}")
print(f"\n  K-Means pixel    : K={km_px['k']}  "
      f"(silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha     : K={km_isl['k']}  "
      f"(silhouette={km_isl['best_sil']:.4f})")
print(f"\n  Exportados em    : {OUT_DIR}")
print(f"    driver_dominante_global.csv")
print(f"    shap_residuals_pixels.pkl  /  shap_residuals_islands.pkl")
print(f"    cluster_residuals_pixels.tif  /  cluster_residuals_islands.tif")
print(f"    cluster_stats_residuals_pixels/islands.csv")
print(f"    partialling_r2.png")
print(f"    elbow_silhouette_pixels/islands.png")
print(f"    radar_barras_pixels/islands.png")
print(f"    scatter_pca.png")
print(f"    mapa_clusters_raster.png")
print("="*65 + "\n")
