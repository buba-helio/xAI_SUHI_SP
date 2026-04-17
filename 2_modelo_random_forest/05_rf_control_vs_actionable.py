# -*- coding: utf-8 -*-
"""
05_rf_control_vs_actionable.py — TCC UHI São Paulo
====================================================
Treina e avalia dois modelos de Random Forest com os hiperparâmetros
otimizados no script 04:

  • Control_14    — todas as 14 variáveis disponíveis (teto de desempenho)
  • Actionable_11 — apenas variáveis sobre as quais é possível intervir

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PARTE A — TREINO  (rodar uma vez; salva todos os artefatos)
  PARTE B — GRÁFICOS (rodar sempre que quiser; carrega dos pickles)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Pré-requisitos:
    outputs/2_modelo_random_forest/checkpoint_step3.pkl
    outputs/2_modelo_random_forest/best_hyperparams.pkl

Saídas — artefatos (Parte A):
    outputs/2_modelo_random_forest/{modelo}/rf_model.pkl
    outputs/2_modelo_random_forest/{modelo}/pixel_arrays.pkl
    outputs/2_modelo_random_forest/{modelo}/cv_results.csv
    outputs/2_modelo_random_forest/control_vs_actionable_comparison.csv

Saídas — gráficos (Parte B):
    outputs/2_modelo_random_forest/{modelo}/feature_importance.png
    outputs/2_modelo_random_forest/{modelo}/scatter_pred_vs_obs.png
    outputs/2_modelo_random_forest/{modelo}/lst_prediction_map.png
    outputs/2_modelo_random_forest/control_vs_actionable_comparison.png
    outputs/2_modelo_random_forest/scatter_comparison.png

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""

import sys
import gc
import pickle
import time
from pathlib import Path

# ── Permite importar config.py a partir da raiz do projeto ───────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from config import OUTPUT_DIR, SEED, LABELS_PT_SHORT, BOUNDARY_PATH

np.random.seed(SEED)

OUT_DIR = OUTPUT_DIR / "2_modelo_random_forest"

MODELS = ["Control_14", "Actionable_11"]


# Definida aqui para estar disponível tanto na Parte A quanto na Parte B,
# independentemente de qual célula for executada primeiro no Spyder.
def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    r2   = float(1 - np.sum((y_true - y_pred)**2)
                       / np.sum((y_true - y_true.mean())**2))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


#%% =============================================================================
# ██████████████████████████████████████████████████████████████████████████████
# PARTE A — TREINO
# Rodar uma única vez. Salva rf_model.pkl, pixel_arrays.pkl e cv_results.csv
# para cada modelo, além do CSV de comparação.
# Para regenerar apenas gráficos, pule direto para a PARTE B.
# ██████████████████████████████████████████████████████████████████████████████
# =============================================================================

print("\n" + "="*65)
print("05 — PARTE A: TREINO — TCC UHI São Paulo")
print("="*65)


#%% A1) CARREGAR CHECKPOINT DO SCRIPT 03

CHECKPOINT = OUT_DIR / "checkpoint_step3.pkl"

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"\n  Checkpoint não encontrado: {CHECKPOINT}\n"
        "  Execute primeiro 03_CVblocks_TrainTestSplit.py"
    )

print(f"\nCarregando checkpoint do script 03 ...")
t0 = time.time()
with open(CHECKPOINT, "rb") as f:
    ck = pickle.load(f)
print(f"  Carregado em {time.time() - t0:.1f}s")

rasters          = ck["rasters"]
nodata_map       = ck["nodata_map"]
sp_mask          = ck["sp_mask"]
meta             = ck["meta"]
ref_crs          = ck["ref_crs"]
ref_transform    = ck["ref_transform"]
pixel_size_m     = ck["pixel_size_m"]
height           = ck["height"]
width            = ck["width"]
block_size_px    = ck["block_size_px"]
train_blocks_set = ck["train_blocks_set"]
test_blocks_set  = ck["test_blocks_set"]
fold_data        = ck["fold_data"]
BLOCK_SIZE_M     = ck["BLOCK_SIZE_M"]
BUFFER_SIZE_M    = ck["BUFFER_SIZE_M"]
n_folds          = len(fold_data)

print(f"  Folds de CV  : {n_folds}  (definidos no script 03)")
print(f"  Blocos       : {BLOCK_SIZE_M} m | Buffer: {BUFFER_SIZE_M} m")
print(f"  Pixels SP    : {sp_mask.sum():,}")


#%% A2) CARREGAR MELHORES HIPERPARÂMETROS DO SCRIPT 04

HYPERPARAMS_PATH = OUT_DIR / "best_hyperparams.pkl"

if not HYPERPARAMS_PATH.exists():
    raise FileNotFoundError(
        f"\n  Hiperparâmetros não encontrados: {HYPERPARAMS_PATH}\n"
        "  Execute primeiro 04_rf_hyperparameter_tuning.py"
    )

with open(HYPERPARAMS_PATH, "rb") as f:
    best_hyperparams = pickle.load(f)

print(f"\nHiperparâmetros carregados do script 04:")
for k, v in best_hyperparams.items():
    print(f"  {k:<20} = {v}")


#%% A3) DEFINIR OS DOIS CONJUNTOS DE FEATURES

TARGET = "LST"

# Control_14: todas as variáveis disponíveis — teto de desempenho.
# Inclui variáveis topográficas (DEM, Slope, CosAspect) que descrevem
# o contexto físico mas não são acionáveis por política urbana.
CONTROL_FEATURES = [
    "DEM", "Slope", "CosAspect",
    "NDVI", "NDBI", "MNDWI", "NDMI",
    "Albedo", "Emissivity",
    "LST_Range", "NDVI_spatial_std",
    "GHSL_population", "GHSL_BuiltUpVolume", "Imperviousness",
]

# Actionable_11: variáveis sobre as quais intervenções urbanas são viáveis.
# Removidas: DEM, Slope, CosAspect (topografia — não modificável).
ACTIONABLE_FEATURES = [
    "NDVI", "NDBI", "MNDWI", "NDMI",
    "Albedo", "Emissivity",
    "LST_Range", "NDVI_spatial_std",
    "GHSL_population", "GHSL_BuiltUpVolume", "Imperviousness",
]

FEATURE_SETS = {
    "Control_14":    CONTROL_FEATURES,
    "Actionable_11": ACTIONABLE_FEATURES,
}

print(f"\nModelos a treinar:")
for name, feats in FEATURE_SETS.items():
    print(f"  {name:<15} ({len(feats)} features)")


#%% A4) FUNÇÕES AUXILIARES

def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


def build_valid_mask(feature_names):
    """Pixels sem NaN e sem nodata em TODAS as variáveis + target."""
    mask = ~np.isnan(rasters[TARGET])
    mask &= ~_is_nodata(rasters[TARGET], nodata_map.get(TARGET))
    for name in feature_names:
        mask &= ~np.isnan(rasters[name])
        mask &= ~_is_nodata(rasters[name], nodata_map.get(name))
    return mask


def extract_pixels(block_set, valid_mask, feature_names):
    """Extrai X, y e coords dos pixels dentro de block_set com dados válidos."""
    master = sp_mask & valid_mask
    rows_all, cols_all = np.where(master)
    br = rows_all // block_size_px
    bc = cols_all // block_size_px
    in_set = np.array(
        [(int(r), int(c)) in block_set for r, c in zip(br, bc)], dtype=bool
    )
    rows_px = rows_all[in_set]
    cols_px = cols_all[in_set]
    X      = np.column_stack(
        [rasters[n][rows_px, cols_px] for n in feature_names]
    ).astype("float32")
    y      = rasters[TARGET][rows_px, cols_px].astype("float32")
    coords = np.column_stack([rows_px, cols_px]).astype("int32")
    return X, y, coords


def assign_fold_indices(coords_train):
    """Traduz fold_data em índices de pixel dentro de coords_train."""
    br_tr = coords_train[:, 0] // block_size_px
    bc_tr = coords_train[:, 1] // block_size_px
    folds = []
    for fold_idx, fd in enumerate(fold_data.values(), start=1):
        val_mask = np.array(
            [(int(r), int(c)) in fd["val_blocks_set"]
             for r, c in zip(br_tr, bc_tr)], dtype=bool
        )
        train_mask = np.array(
            [(int(r), int(c)) in fd["train_blocks_used"]
             for r, c in zip(br_tr, bc_tr)], dtype=bool
        )
        folds.append({
            "fold":      fold_idx,
            "train_idx": np.where(train_mask)[0],
            "val_idx":   np.where(val_mask)[0],
            "n_train":   int(train_mask.sum()),
            "n_val":     int(val_mask.sum()),
            "n_buffer":  fd["n_buffer"],
        })
    return folds


#%% A5) LOOP DE TREINO

comparison_rows = []

for model_name, feature_names in FEATURE_SETS.items():

    print("\n" + "="*65)
    print(f"MODELO: {model_name}  ({len(feature_names)} features)")
    print("="*65)

    model_dir = OUT_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    valid_mask = build_valid_mask(feature_names)

    X_train, y_train, coords_train = extract_pixels(
        train_blocks_set, valid_mask, feature_names
    )
    X_test, y_test, coords_test = extract_pixels(
        test_blocks_set, valid_mask, feature_names
    )
    print(f"\nPixels de treino : {len(y_train):,}")
    print(f"Pixels de teste  : {len(y_test):,}")

    print(f"\nAtribuindo índices de pixel aos {n_folds} folds ...")
    folds = assign_fold_indices(coords_train)

    print(f"\nValidação cruzada — {n_folds} folds:")
    cv_rows = []

    for fd in folds:
        t_fold = time.time()
        print(f"  Fold {fd['fold']}/{n_folds}  "
              f"treino={fd['n_train']:,} px ... ", end="", flush=True)

        rf_cv = RandomForestRegressor(**{**best_hyperparams, "oob_score": False})
        rf_cv.fit(X_train[fd["train_idx"]], y_train[fd["train_idx"]])
        y_pred_val = rf_cv.predict(X_train[fd["val_idx"]])
        m = compute_metrics(y_train[fd["val_idx"]], y_pred_val)

        print(f"RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R²={m['R2']:.4f}  "
              f"({time.time() - t_fold:.0f}s)")

        cv_rows.append({**m,
                        "fold":     fd["fold"],
                        "n_train":  fd["n_train"],
                        "n_val":    fd["n_val"],
                        "n_buffer": fd["n_buffer"]})
        del rf_cv, y_pred_val
        gc.collect()

    cv_df   = pd.DataFrame(cv_rows).set_index("fold")
    cv_mean = cv_df[["MAE","RMSE","R2"]].mean()
    cv_std  = cv_df[["MAE","RMSE","R2"]].std()

    print(f"\n  CV média → "
          f"MAE={cv_mean['MAE']:.4f}±{cv_std['MAE']:.4f}  "
          f"RMSE={cv_mean['RMSE']:.4f}±{cv_std['RMSE']:.4f}  "
          f"R²={cv_mean['R2']:.4f}±{cv_std['R2']:.4f}")

    cv_df.to_csv(model_dir / "cv_results.csv")

    print(f"\nTreinando modelo final (n_estimators={best_hyperparams['n_estimators']}) ...")
    t0 = time.time()
    rf_final = RandomForestRegressor(**best_hyperparams)
    rf_final.fit(X_train, y_train)
    print(f"  Concluído em {time.time() - t0:.0f}s  |  OOB R²: {rf_final.oob_score_:.4f}")

    y_pred_test  = rf_final.predict(X_test)
    metrics_test = compute_metrics(y_test, y_pred_test)
    print(f"\nDesempenho no TESTE holdout:")
    print(f"  MAE  = {metrics_test['MAE']:.4f} °C")
    print(f"  RMSE = {metrics_test['RMSE']:.4f} °C")
    print(f"  R²   = {metrics_test['R2']:.4f}")

    # Salvar modelo
    with open(model_dir / "rf_model.pkl", "wb") as f:
        pickle.dump(rf_final, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Salvar pixel arrays — inclui tudo que os gráficos precisam
    pixel_arrays = {
        "model_name":    model_name,
        "feature_names": feature_names,
        "X_train":       X_train,
        "y_train":       y_train,
        "coords_train":  coords_train,
        "X_test":        X_test,
        "y_test":        y_test,
        "coords_test":   coords_test,
        "y_pred_test":   y_pred_test,
        "metrics_test":  metrics_test,
        "sp_mask":       sp_mask,
        "meta":          meta,
        "ref_crs":       ref_crs,
        "ref_transform": ref_transform,
        "pixel_size_m":  pixel_size_m,
        "height":        height,
        "width":         width,
        "rasters":       {k: rasters[k] for k in [TARGET] + feature_names},
        "nodata_map":    {k: nodata_map.get(k) for k in [TARGET] + feature_names},
    }
    with open(model_dir / "pixel_arrays.pkl", "wb") as f:
        pickle.dump(pixel_arrays, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\nArtefatos salvos → {model_dir}")

    comparison_rows.append({
        "model":          model_name,
        "n_features":     len(feature_names),
        "n_train_px":     len(y_train),
        "n_test_px":      len(y_test),
        "oob_R2":         round(rf_final.oob_score_, 4),
        "cv_MAE_mean":    round(cv_mean["MAE"],  4),
        "cv_MAE_std":     round(cv_std["MAE"],   4),
        "cv_RMSE_mean":   round(cv_mean["RMSE"], 4),
        "cv_RMSE_std":    round(cv_std["RMSE"],  4),
        "cv_R2_mean":     round(cv_mean["R2"],   4),
        "cv_R2_std":      round(cv_std["R2"],    4),
        "test_MAE":       metrics_test["MAE"],
        "test_RMSE":      metrics_test["RMSE"],
        "test_R2":        metrics_test["R2"],
    })

    del X_train, y_train, X_test, y_test, coords_train, coords_test
    del y_pred_test, rf_final, pixel_arrays, valid_mask, folds, cv_df
    gc.collect()

# Salvar CSV de comparação
comp_df = pd.DataFrame(comparison_rows).set_index("model")
comp_df.to_csv(OUT_DIR / "control_vs_actionable_comparison.csv")

ctrl       = comp_df.loc["Control_14"]
act        = comp_df.loc["Actionable_11"]
delta_rmse = act["test_RMSE"] - ctrl["test_RMSE"]
delta_r2   = ctrl["test_R2"]  - act["test_R2"]
delta_mae  = act["test_MAE"]  - ctrl["test_MAE"]

print("\n" + "="*65)
print("PARTE A CONCLUÍDA")
print("="*65)
print(f"\nCusto da restrição acionável:")
print(f"  ΔRMSE = +{delta_rmse:.4f} °C")
print(f"  ΔMAE  = +{delta_mae:.4f} °C")
print(f"  ΔR²   = -{delta_r2:.4f}")
print(f"\nPróximo passo → rodar PARTE B para gerar os gráficos")
print("="*65 + "\n")

#%%
# =============================================================================
# ██████████████████████████████████████████████████████████████████████████████
# PARTE B — GRÁFICOS
# Pode ser rodada sozinha a qualquer momento — independente da Parte A.
# Carrega rf_model.pkl, pixel_arrays.pkl e comparison.csv dos pickles salvos.
# Para rodar só esta parte no Spyder: selecione a célula B1 e pressione
# Ctrl+Enter para executar a partir daqui.
# ██████████████████████████████████████████████████████████████████████████████
# =============================================================================
#%% B1) CARREGAR ARTEFATOS SALVOS

print("\n" + "="*65)
print("05 — PARTE B: GRÁFICOS — TCC UHI São Paulo")
print("="*65)

DISPLAY_NAMES = {
    "Control_14":    "Controle (14)",
    "Actionable_11": "Intervenção (11)",
}
# Recarregar OUT_DIR e MODELS caso a Parte B seja rodada isoladamente
OUT_DIR = OUTPUT_DIR / "2_modelo_random_forest"
MODELS  = ["Control_14", "Actionable_11"]

# Carregar boundary para o mapa de predição
boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")

# Carregar CSV de comparação — necessário para o gráfico de barras
comp_df = pd.read_csv(OUT_DIR / "control_vs_actionable_comparison.csv",
                      index_col="model")

# Recarregar hiperparâmetros — necessário para o suptitle do gráfico comparativo
with open(OUT_DIR / "best_hyperparams.pkl", "rb") as f:
    best_hyperparams = pickle.load(f)

delta_rmse = (comp_df.loc["Actionable_11","test_RMSE"]
              - comp_df.loc["Control_14","test_RMSE"])
delta_r2   = (comp_df.loc["Control_14","test_R2"]
              - comp_df.loc["Actionable_11","test_R2"])
delta_mae  = (comp_df.loc["Actionable_11","test_MAE"]
              - comp_df.loc["Control_14","test_MAE"])

print(f"\nCSV de comparação carregado.")
print(f"  ΔRMSE = +{delta_rmse:.4f} °C")
print(f"  ΔMAE  = +{delta_mae:.4f} °C")
print(f"  ΔR²   = -{delta_r2:.4f}")


#%% B2) GRÁFICOS POR MODELO

for model_name in MODELS:

    print(f"\n--- Gerando gráficos: {model_name} ---")

    model_dir = OUT_DIR / model_name

    # Carregar pixel_arrays e rf_model
    with open(model_dir / "pixel_arrays.pkl", "rb") as f:
        pa = pickle.load(f)
    with open(model_dir / "rf_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    feature_names = pa["feature_names"]
    y_test        = pa["y_test"]
    y_pred_test   = pa["y_pred_test"]
    metrics_test  = compute_metrics(y_test, y_pred_test)   # recalculado — compatível com pickles antigos
    coords_test   = pa["coords_test"]
    sp_mask_b     = pa["sp_mask"]
    height_b      = pa["height"]
    width_b       = pa["width"]

    # Reprojetar boundary se necessário
    if boundary.crs != pa["ref_crs"]:
        boundary_b = boundary.to_crs(pa["ref_crs"])
    else:
        boundary_b = boundary

    # ── Gráfico 1 — Importância de features (MDI) ────────────────────────────
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)
    labels      = [LABELS_PT_SHORT.get(f, f)
                   for f in np.array(feature_names)[indices]]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.38 * len(feature_names))))
    bars = ax.barh(range(len(indices)), importances[indices],
                   color="steelblue", alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Importância (MDI — Mean Decrease Impurity)", fontsize=9)
    ax.set_title(f"Importância de Features — {model_name}", fontweight="bold")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlim(0, importances.max() * 1.18)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    plt.savefig(model_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"  feature_importance.png salvo")

    # ── Gráfico 2 — Dispersão predito × observado ────────────────────────────
    rng  = np.random.default_rng(SEED)
    n    = len(y_test)
    idx  = rng.choice(n, min(n, 80_000), replace=False) if n > 80_000 else np.arange(n)
    vmin = min(y_test.min(), y_pred_test.min())
    vmax = max(y_test.max(), y_pred_test.max())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test[idx], y_pred_test[idx],
               alpha=0.07, s=1.5, color="steelblue", rasterized=True)
    ax.plot([vmin, vmax], [vmin, vmax], "r--", linewidth=1.2, label="1:1")
    ax.set_xlabel("LST observada (°C)", fontsize=10)
    ax.set_ylabel("LST predita (°C)",   fontsize=10)
    ax.set_title(
        f"{model_name} — Holdout de Teste\n"
        f"MAE={metrics_test['MAE']:.3f} | "
        f"RMSE={metrics_test['RMSE']:.3f} | "
        f"R²={metrics_test['R2']:.4f}",
        fontsize=9, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.set_xlim(vmin, vmax); ax.set_ylim(vmin, vmax)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(model_dir / "scatter_pred_vs_obs.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"  scatter_pred_vs_obs.png salvo")

    # ── Gráfico 3 — Mapa de LST predita ──────────────────────────────────────
    pred_raster = np.full((height_b, width_b), np.nan, dtype="float32")
    pred_raster[coords_test[:, 0], coords_test[:, 1]] = y_pred_test

    valid_pred  = pred_raster[sp_mask_b & ~np.isnan(pred_raster)]
    vmin_map    = float(np.nanpercentile(valid_pred, 2))
    vmax_map    = float(np.nanpercentile(valid_pred, 98))

    cmap = plt.get_cmap("hot_r").copy()
    cmap.set_bad("lightgray", alpha=0.4)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(pred_raster, cmap=cmap, vmin=vmin_map, vmax=vmax_map,
                   interpolation="nearest", aspect="equal")
    boundary_b.boundary.plot(ax=ax, edgecolor="black", linewidth=0.8, zorder=5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("LST predita (°C)", fontsize=9)
    ax.set_title(
        f"LST Predita — {model_name}\n(pixels do holdout de teste)",
        fontweight="bold", fontsize=10
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(model_dir / "lst_prediction_map.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"  lst_prediction_map.png salvo")

    del pa, rf_model, pred_raster
    gc.collect()


#%% B3) GRÁFICO DE COMPARAÇÃO (barras)

colors = {"Control_14": "steelblue", "Actionable_11": "darkorange"}

fig, axes = plt.subplots(1, 3, figsize=(6.30, 2.66), constrained_layout=True)

for ax, (metric, title) in zip(axes, [
    ("test_MAE",  "MAE (°C)"),
    ("test_RMSE", "RMSE (°C)"),
    ("test_R2",   "R²"),
]):
    for i, (model, row) in enumerate(comp_df.iterrows()):
        bar = ax.bar(i, row[metric], color=colors[model],
                     alpha=0.85, width=0.5, edgecolor="white")
        ax.bar_label(bar, fmt="%.4f", padding=10, fontsize=8.5)

    cv_metric  = metric.replace("test_", "cv_") + "_mean"
    cv_std_col = metric.replace("test_", "cv_") + "_std"
    if cv_metric in comp_df.columns:
        ax.errorbar(range(len(comp_df)),
                    comp_df[cv_metric], yerr=comp_df[cv_std_col],
                    fmt="none", color="black", capsize=5, linewidth=1.2,
                    label="CV (média ± 1σ)")

    ax.set_xticks(range(len(comp_df)))
    ax.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in comp_df.index], fontsize=7)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    if metric == "test_RMSE":
        ax.legend(fontsize=8, framealpha=0.8)

    vals   = list(comp_df[metric])
    margin = (max(vals) - min(vals)) * 3 if max(vals) != min(vals) else max(vals) * 0.05
    ax.set_ylim(min(vals) - margin, max(vals) + margin * 2)

plt.suptitle(
    "Controle (14 features) vs. Acionável (11 features)\n"
    f"max_features={best_hyperparams['max_features']}  "
    f"min_samples_leaf={best_hyperparams['min_samples_leaf']}  "
    f"n_estimators={best_hyperparams['n_estimators']}",
    fontweight="bold", fontsize=9
)
plt.savefig(OUT_DIR / "control_vs_actionable_comparison.png",
            dpi=150, bbox_inches="tight")
plt.show(); plt.close()
print(f"\n  control_vs_actionable_comparison.png salvo")


#%% B4) SCATTER LADO A LADO — Control_14 vs Actionable_11

rng  = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 2, figsize=(6.30, 3.6), constrained_layout=True)

for ax, model_name in zip(axes, MODELS):

    with open(OUT_DIR / model_name / "pixel_arrays.pkl", "rb") as f:
        pa = pickle.load(f)

    y_test      = pa["y_test"]
    y_pred_test = pa["y_pred_test"]
    metrics     = compute_metrics(y_test, y_pred_test)   # recalculado — compatível com pickles antigos

    n   = len(y_test)
    idx = rng.choice(n, min(n, 80_000), replace=False) if n > 80_000 else np.arange(n)

    vmin = min(y_test.min(), y_pred_test.min())
    vmax = max(y_test.max(), y_pred_test.max())

    ax.scatter(y_test[idx], y_pred_test[idx],
               alpha=0.07, s=1.5, color="steelblue", rasterized=True)
    ax.plot([vmin, vmax], [vmin, vmax], "r--", linewidth=1.2, label="1:1")
    ax.set_xlabel("LST observada (°C)", fontsize=8)
    ax.set_ylabel("LST predita (°C)",   fontsize=8)
    ax.set_title(
        f"{DISPLAY_NAMES.get(model_name, model_name)}\n"
        f"MAE={metrics_test['MAE']:.3f} | RMSE={metrics_test['RMSE']:.3f} | R²={metrics_test['R2']:.3f}",
        fontsize=8, 
    )

    ax.set_xlim(vmin, vmax); ax.set_ylim(vmin, vmax)
    ax.set_aspect("equal")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    del pa

plt.suptitle(
    "Dispersão Predito × Observado — Holdout de Teste\n"
    "Controle (14 features) vs. Acionável (11 features)",
    fontweight="bold", fontsize=10
)
plt.savefig(OUT_DIR / "scatter_comparison.png", dpi=300, bbox_inches="tight")
plt.show(); plt.close()
print(f"  scatter_comparison.png salvo")


#%% B5) RESUMO FINAL

print("\n" + "="*65)
print("RESUMO — 05_rf_control_vs_actionable.py")
print("="*65)
print(f"\nCusto da restrição acionável:")
print(f"  ΔRMSE = +{delta_rmse:.4f} °C")
print(f"  ΔMAE  = +{delta_mae:.4f} °C")
print(f"  ΔR²   = -{delta_r2:.4f}")
print(f"\nGráficos por modelo → outputs/2_modelo_random_forest/{{modelo}}/")
print(f"  feature_importance.png")
print(f"  scatter_pred_vs_obs.png")
print(f"  lst_prediction_map.png")
print(f"\nGráficos globais → outputs/2_modelo_random_forest/")
print(f"  control_vs_actionable_comparison.png")
print(f"  scatter_comparison.png")
print(f"\nPróximo passo → 06_shap_global.py")
print("="*65 + "\n")
