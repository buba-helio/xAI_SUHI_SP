# -*- coding: utf-8 -*-
"""
08d_vif.py — TCC UHI São Paulo
================================
Variance Inflation Factor (VIF) sobre os valores SHAP dos pixels UHI.
Identifica multicolinearidade entre features no espaço causal e
seleciona o subconjunto com menor redundância para clustering.

Pipeline:
  1) Carregar modelo RF e produtos do script 07
  2) Calcular SHAP em batches
  3) Remover NDMI (redundante, r=0.958 com NDBI)
  4) Calcular VIF iterativamente — remove a feature com maior VIF
     enquanto VIF_max > threshold, reportando cada passo no console
  5) K-Means sobre o subconjunto de features selecionadas pelo VIF
     (pixel e ilha)
  6) Exportar TIFs, CSVs e gráficos

O VIF de uma feature i é definido como:
  VIF_i = 1 / (1 - R²_i)
onde R²_i é o coeficiente de determinação da regressão de feature_i
sobre todas as demais features. VIF=1 → sem multicolinearidade;
VIF>5 → redundância moderada; VIF>10 → redundância severa.

Saídas → outputs/3_analise_SHAP/08d_vif/
  vif_inicial.csv             — VIF de todas as features (antes da seleção)
  vif_final.csv               — VIF das features selecionadas
  vif_iterativo.png           — evolução do VIF por passo de remoção
  cluster_vif_pixels.tif
  cluster_vif_islands.tif
  cluster_stats_vif_pixels.csv
  cluster_stats_vif_islands.csv
  elbow_silhouette_pixels.png
  elbow_silhouette_islands.png
  radar_barras_pixels.png
  radar_barras_islands.png
  scatter_pca.png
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score, r2_score
from sklearn.preprocessing import StandardScaler
import shap

from config import (RASTER_FILES, BOUNDARY_PATH, OUTPUT_DIR,
                    SEED, LABELS_PT_SHORT)

print("\n" + "="*65)
print("08d — VIF — TCC UHI São Paulo")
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
VIF_THRESHOLD     = 5.0    # features com VIF > threshold são removidas
K_RANGE           = range(3, 10)
NODATA_OUT        = -9999.0

RF_DIR   = OUTPUT_DIR / "2_modelo_random_forest"
SHAP_DIR = OUTPUT_DIR / "3_analise_SHAP"
OUT_DIR  = SHAP_DIR / "08d_vif"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

print(f"\n  Modelo        : {MODEL_NAME}")
print(f"  Batch size    : {BATCH_SIZE:,}")
print(f"  K range       : {list(K_RANGE)}")
print(f"  Drop inicial  : {FEATURE_DROP}")
print(f"  VIF threshold : {VIF_THRESHOLD}")
print(f"  Saída         : {OUT_DIR}")


# =============================================================================
#%% 2) FUNÇÕES AUXILIARES
# =============================================================================

def compute_vif(profiles, feat_names):
    """Calcula VIF para cada feature via regressão linear sobre as demais."""
    n   = profiles.shape[1]
    vif = np.zeros(n)
    for i in range(n):
        X_others = np.delete(profiles, i, axis=1)
        y        = profiles[:, i]
        lr       = LinearRegression().fit(X_others, y)
        r2       = float(r2_score(y, lr.predict(X_others)))
        # Clamp r2 para evitar VIF infinito por colinearidade perfeita
        r2       = min(r2, 0.9999)
        vif[i]   = 1.0 / (1.0 - r2)
    return vif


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

# Normalizar antes do VIF (VIF é calculado em escala padronizada)
scaler_vif  = StandardScaler()
shap_scaled = scaler_vif.fit_transform(shap_vals)

print(f"\nFeatures após remoção de {FEATURE_DROP}: {n_features}")
print(f"  {feature_names}")


# =============================================================================
#%% 8) VIF ITERATIVO
# =============================================================================

print("\n" + "="*65)
print(f"VIF ITERATIVO  (threshold = {VIF_THRESHOLD})")
print("="*65)

# Calcular VIF inicial sobre todas as features
vif_initial = compute_vif(shap_scaled, feature_names)

print(f"\n  VIF inicial:")
print(f"  {'Feature':<25}  {'VIF':>8}")
print("  " + "-"*36)
for fi in np.argsort(vif_initial)[::-1]:
    marker = "  ← remover" if vif_initial[fi] > VIF_THRESHOLD else ""
    print(f"  {labels_short[fi]:<25}  {vif_initial[fi]:>8.3f}{marker}")

# Salvar VIF inicial
pd.DataFrame({
    "feature":     feature_names,
    "label":       labels_short,
    "vif_initial": vif_initial.round(4),
}).sort_values("vif_initial", ascending=False).to_csv(
    OUT_DIR / "vif_inicial.csv", index=False)
print(f"\n  Salvo: vif_inicial.csv")

# Loop iterativo de remoção
active_names  = feature_names[:]
active_labels = labels_short[:]
active_data   = shap_scaled.copy()
removed       = []
vif_history   = []   # lista de (passo, {feat: vif}) para o gráfico

step = 0
print(f"\n  Seleção iterativa:")

while True:
    vif_cur = compute_vif(active_data, active_names)
    vif_history.append({n: v for n, v in zip(active_labels, vif_cur)})
    max_vif = vif_cur.max()
    max_fi  = int(vif_cur.argmax())

    if max_vif <= VIF_THRESHOLD:
        print(f"\n  Convergido: todas as features com VIF ≤ {VIF_THRESHOLD}")
        break

    removed_feat  = active_names[max_fi]
    removed_label = active_labels[max_fi]
    print(f"  Passo {step+1}: remove '{removed_label}'  "
          f"(VIF={max_vif:.3f})")

    removed.append({"step": step+1, "feature": removed_feat,
                    "label": removed_label, "vif": round(max_vif, 4)})
    active_names  = [n for i, n in enumerate(active_names)  if i != max_fi]
    active_labels = [l for i, l in enumerate(active_labels) if i != max_fi]
    active_data   = np.delete(active_data, max_fi, axis=1)
    step         += 1

    if len(active_names) < 2:
        print("  Apenas 1 feature restante — interrompendo")
        break

vif_final = compute_vif(active_data, active_names)
n_selected = len(active_names)

print(f"\n  Features selecionadas ({n_selected}):")
print(f"  {'Feature':<25}  {'VIF final':>10}")
print("  " + "-"*38)
for n, l, v in sorted(zip(active_names, active_labels, vif_final),
                       key=lambda x: -x[2]):
    print(f"  {l:<25}  {v:>10.3f}")

if removed:
    print(f"\n  Features removidas ({len(removed)}):")
    for r in removed:
        print(f"    Passo {r['step']}: {r['label']}  (VIF={r['vif']})")

# Salvar VIF final
pd.DataFrame({
    "feature":   active_names,
    "label":     active_labels,
    "vif_final": vif_final.round(4),
    "selected":  True,
}).sort_values("vif_final", ascending=False).to_csv(
    OUT_DIR / "vif_final.csv", index=False)
print(f"\n  Salvo: vif_final.csv")


# =============================================================================
#%% 9) GRÁFICO VIF ITERATIVO
# =============================================================================

print("\nGerando gráfico VIF iterativo ...")

all_labels_seen = []
for d in vif_history:
    for l in d:
        if l not in all_labels_seen:
            all_labels_seen.append(l)

n_steps = len(vif_history)
fig, ax = plt.subplots(figsize=(max(6, n_steps * 1.2), 5),
                       constrained_layout=True)

cmap_feat = plt.cm.get_cmap("tab10", len(all_labels_seen))
x_steps   = np.arange(n_steps)

for fi, lbl in enumerate(all_labels_seen):
    y_vals = []
    x_vals = []
    for si, d in enumerate(vif_history):
        if lbl in d:
            x_vals.append(si)
            y_vals.append(d[lbl])
    ax.plot(x_vals, y_vals, marker="o", markersize=5,
            color=cmap_feat(fi), linewidth=1.5, label=lbl)
    # Anotar o último ponto
    if y_vals:
        ax.annotate(lbl, xy=(x_vals[-1], y_vals[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    fontsize=6.5, va="center",
                    color=cmap_feat(fi))

ax.axhline(VIF_THRESHOLD, color="red", linestyle="--",
           linewidth=1.2, alpha=0.8, label=f"Threshold ({VIF_THRESHOLD})")
ax.set_xlabel("Passo de remoção", fontsize=9)
ax.set_ylabel("VIF", fontsize=9)
ax.set_xticks(x_steps)
ax.set_xticklabels(
    [f"Inicial" if i == 0 else f"Após remover\n{removed[i-1]['label']}"
     for i in range(n_steps)],
    fontsize=7, rotation=15, ha="right"
)
ax.grid(alpha=0.3)
ax.set_title(
    f"VIF iterativo — espaço SHAP (threshold={VIF_THRESHOLD})\n"
    f"Features removidas: "
    f"{', '.join([r['label'] for r in removed]) if removed else 'nenhuma'}",
    fontweight="bold", fontsize=9
)
ax.legend(fontsize=7, loc="upper right", framealpha=0.8,
          ncol=max(1, len(all_labels_seen)//8))
plt.savefig(OUT_DIR / "vif_iterativo.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"  Salvo: vif_iterativo.png")


# =============================================================================
#%% 10) EXTRAIR SHAP DAS FEATURES SELECIONADAS
# =============================================================================

# Voltar ao espaço original (não normalizado) para clustering e visualização
sel_idx       = [feature_names.index(n) for n in active_names]
shap_selected = shap_vals[:, sel_idx]          # pixels — não normalizado
sel_labels    = [LABELS_PT_SHORT.get(n, n) for n in active_names]
n_sel         = len(active_names)

print(f"\nFeatures selecionadas pelo VIF ({n_sel}): {active_names}")


# =============================================================================
#%% 11) AGREGAR POR ILHA
# =============================================================================

print("\nAgregando por ilha ...")

id_to_idx    = {int(oid): i for i, oid in enumerate(island_ids)}
shap_isl_sel = np.zeros((n_islands, n_sel), dtype="float32")

for oid in island_ids:
    idx      = id_to_idx[int(oid)]
    mask_isl = uhi_obj_ids == int(oid)
    if mask_isl.sum() == 0:
        continue
    shap_isl_sel[idx] = shap_selected[mask_isl].mean(axis=0)

print(f"  Agregado para {n_islands:,} ilhas")


# =============================================================================
#%% 12) K-MEANS
# =============================================================================

print("\n" + "="*65)
print("K-MEANS — FEATURES SELECIONADAS PELO VIF")
print("="*65)

km_px  = run_kmeans(shap_selected, "pixel")
km_isl = run_kmeans(shap_isl_sel,  "ilha")

for c in range(km_px["k"]):
    n_c = int((km_px["labels"] == c).sum())
    print(f"  [pixel] Cluster {c+1}: {n_c:,}  ({n_c/n_uhi_pixels*100:.1f}%)")
for c in range(km_isl["k"]):
    n_c = int((km_isl["labels"] == c).sum())
    print(f"  [ilha]  Cluster {c+1}: {n_c:,}  ({n_c/n_islands*100:.1f}%)")


# =============================================================================
#%% 13) EXPORTAR TIFs
# =============================================================================

print("\nExportando TIFs ...")

out_meta = orig_meta.copy()
out_meta.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="lzw")

clust_px = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
clust_px[uhi_rows, uhi_cols] = (km_px["labels"] + 1).astype("float32")
with rasterio.open(OUT_DIR / "cluster_vif_pixels.tif", "w", **out_meta) as dst:
    dst.write(clust_px, 1)
del clust_px; gc.collect()
print("  Salvo: cluster_vif_pixels.tif")

isl_map   = dict(zip(island_ids.tolist(), (km_isl["labels"] + 1).tolist()))
clust_isl = np.full((orig_height, orig_width), NODATA_OUT, dtype="float32")
for oid, clust in isl_map.items():
    clust_isl[uhi_ids_raster == oid] = float(clust)
with rasterio.open(OUT_DIR / "cluster_vif_islands.tif", "w", **out_meta) as dst:
    dst.write(clust_isl, 1)
del clust_isl; gc.collect()
print("  Salvo: cluster_vif_islands.tif")


# =============================================================================
#%% 14) CSVs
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
            row[f"shap_mean_{feat}"] = round(
                float(profiles[mask_c, fi].mean()), 5)
        if extra_df is not None:
            sub = extra_df[mask_c]
            row["area_km2_mean"]   = round(float(sub["area_km2"].mean()), 4)
            row["lst_mean_c_mean"] = round(float(sub["lst_mean"].mean()), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

cluster_stats_csv(km_px["labels"], shap_selected, km_px["k"],
                  active_names,
                  OUT_DIR / "cluster_stats_vif_pixels.csv")
cluster_stats_csv(km_isl["labels"], shap_isl_sel, km_isl["k"],
                  active_names,
                  OUT_DIR / "cluster_stats_vif_islands.csv",
                  extra_df=stats_07.reset_index(drop=True))
print("  Salvos: cluster_stats_vif_pixels/islands.csv")


# =============================================================================
#%% 15) GRÁFICOS
# =============================================================================

print("\nGerando gráficos ...")

plot_elbow_silhouette(km_px,
    f"VIF — Pixel | features={n_sel} | K={km_px['k']}",
    OUT_DIR / "elbow_silhouette_pixels.png")
plot_elbow_silhouette(km_isl,
    f"VIF — Ilha | features={n_sel} | K={km_isl['k']}",
    OUT_DIR / "elbow_silhouette_islands.png")

plot_radar_barras(
    km_px["labels"],  shap_selected, km_px["k"],  sel_labels,
    f"SHAP — features selecionadas VIF — Pixel | K={km_px['k']}",
    OUT_DIR / "radar_barras_pixels.png")
plot_radar_barras(
    km_isl["labels"], shap_isl_sel,  km_isl["k"], sel_labels,
    f"SHAP — features selecionadas VIF — Ilha | K={km_isl['k']}",
    OUT_DIR / "radar_barras_islands.png")

# Scatter PCA
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, (km_res, profiles, scale_label) in zip(axes, [
    (km_px,  shap_selected, "Pixel"),
    (km_isl, shap_isl_sel,  "Ilha"),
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
    ax.set_title(f"PCA SHAP VIF — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.5, markerscale=4, framealpha=0.7)
    ax.grid(alpha=0.2)
plt.suptitle(f"Scatter PCA — features selecionadas pelo VIF ({n_sel} features)",
             fontweight="bold", fontsize=10)
plt.savefig(OUT_DIR / "scatter_pca.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Mapa raster
fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, (tif_path, km_res, scale_label) in zip(axes, [
    (OUT_DIR / "cluster_vif_pixels.tif",  km_px,  "Pixel"),
    (OUT_DIR / "cluster_vif_islands.tif", km_isl, "Ilha"),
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
    ax.set_title(f"Clusters VIF — {scale_label} | K={k}",
                 fontweight="bold", fontsize=9)
    ax.axis("off")
plt.suptitle(
    f"Tipologias UHI — features selecionadas pelo VIF ({n_sel}) — São Paulo",
    fontweight="bold", fontsize=11)
plt.savefig(OUT_DIR / "mapa_clusters_raster.png", dpi=200, bbox_inches="tight")
plt.show(); plt.close()
print("  Salvos todos os gráficos")


# =============================================================================
#%% 16) RESUMO FINAL
# =============================================================================

print("\n" + "="*65)
print("RESUMO — 08d_vif.py")
print("="*65)
print(f"\n  Modelo            : {MODEL_NAME}  ({N_ESTIMATORS_SHAP} estimadores)")
print(f"  VIF threshold     : {VIF_THRESHOLD}")
print(f"  Features iniciais : {n_features}  (NDMI já excluído)")
print(f"  Features removidas: {len(removed)}  "
      f"→  {[r['label'] for r in removed] if removed else 'nenhuma'}")
print(f"  Features finais   : {n_sel}  →  {active_names}")
print(f"\n  K-Means pixel     : K={km_px['k']}  "
      f"(silhouette={km_px['best_sil']:.4f})")
print(f"  K-Means ilha      : K={km_isl['k']}  "
      f"(silhouette={km_isl['best_sil']:.4f})")
print(f"\n  Exportados em     : {OUT_DIR}")
print(f"    vif_inicial.csv  /  vif_final.csv")
print(f"    vif_iterativo.png")
print(f"    cluster_vif_pixels.tif  /  cluster_vif_islands.tif")
print(f"    cluster_stats_vif_pixels/islands.csv")
print(f"    elbow_silhouette_pixels/islands.png")
print(f"    radar_barras_pixels/islands.png")
print(f"    scatter_pca.png")
print(f"    mapa_clusters_raster.png")
print("="*65 + "\n")
