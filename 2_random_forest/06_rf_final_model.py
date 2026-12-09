# -*- coding: utf-8 -*-
"""
06_rf_final_model.py — UHI São Paulo
====================================
Trains the final Random Forest on the modelling predictors
(config.MODEL_PREDICTORS) using the hyperparameters selected by 05, then
evaluates it on the holdout and writes the diagnostic plots.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PART A — TRAINING  (run once; saves all artifacts)
  PART B — PLOTS (run whenever needed; loads from the pickles)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Prerequisites:
    outputs/2_random_forest/checkpoint_step4.pkl
    outputs/2_random_forest/best_hyperparams.pkl

Outputs → outputs/2_random_forest/AllPredictors/
  rf_model.pkl
  pixel_arrays.pkl
  cv_results.csv

  feature_importance.png
  scatter_pred_vs_obs.png

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.ndimage import binary_dilation

from config import OUTPUT_DIR, SEED, LABELS_SHORT, PREDICTORS, MODEL_PREDICTORS, MODEL_NAME

np.random.seed(SEED)

OUT_DIR = OUTPUT_DIR / "2_random_forest"

MODELS = [MODEL_NAME]


# Defined here so it is available in both Part A and Part B,
# regardless of which cell is run first 
def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    r2   = float(1 - np.sum((y_true - y_pred)**2)
                       / np.sum((y_true - y_true.mean())**2))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


#%% =============================================================================
# ██████████████████████████████████████████████████████████████████████████████
# PART A — TRAINING
# Run once. Saves rf_model.pkl, pixel_arrays.pkl and cv_results.csv
# for each model, plus the comparison CSV.
# To regenerate only the plots, skip straight to PART B.
# ██████████████████████████████████████████████████████████████████████████████
# =============================================================================

print("\n" + "="*65)
print("06 — PART A: TRAINING — UHI São Paulo")
print("="*65)


#%% A1) LOAD CHECKPOINT FROM SCRIPT 04

CHECKPOINT = OUT_DIR / "checkpoint_step4.pkl"

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"\n  Checkpoint not found: {CHECKPOINT}\n"
        "  Run 04_CVblocks_TrainTestSplit.py first"
    )

print(f"\nLoading checkpoint from script 04 ...")
t0 = time.time()
with open(CHECKPOINT, "rb") as f:
    ck = pickle.load(f)
print(f"  Loaded in {time.time() - t0:.1f}s")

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
buffer_px        = ck["buffer_px"]
train_blocks_set = ck["train_blocks_set"]
test_blocks_set  = ck["test_blocks_set"]
fold_data        = ck["fold_data"]
BLOCK_SIZE_M     = ck["BLOCK_SIZE_M"]
BUFFER_SIZE_M    = ck["BUFFER_SIZE_M"]
n_folds          = len(fold_data)

print(f"  CV folds     : {n_folds}  (defined in script 04)")
print(f"  Blocks       : {BLOCK_SIZE_M} m | Buffer: {BUFFER_SIZE_M} m")
print(f"  Pixels SP    : {sp_mask.sum():,}")


#%% A2) LOAD BEST HYPERPARAMETERS FROM SCRIPT 05

HYPERPARAMS_PATH = OUT_DIR / "best_hyperparams.pkl"

if not HYPERPARAMS_PATH.exists():
    raise FileNotFoundError(
        f"\n  Hyperparameters not found: {HYPERPARAMS_PATH}\n"
        "  Run 05_rf_hyperparameter_tuning.py first"
    )

with open(HYPERPARAMS_PATH, "rb") as f:
    best_hyperparams = pickle.load(f)

print(f"\nHyperparameters loaded from script 05:")
for k, v in best_hyperparams.items():
    print(f"  {k:<20} = {v}")

# Fix max_features: whole float (e.g. 2.0) -> int
mf = best_hyperparams.get("max_features")
if isinstance(mf, (float, np.floating)) and mf > 1.0:
    best_hyperparams["max_features"] = int(mf)
elif isinstance(mf, np.integer):
    best_hyperparams["max_features"] = int(mf)
    
#%% A3) DEFINE A SINGLE GROUP WITH ALL FEATURES

TARGET = "LST"

ALL_FEATURES = PREDICTORS

FEATURE_SETS = {
    MODEL_NAME: MODEL_PREDICTORS,
}

print(f"\nModels to train:")
for name, feats in FEATURE_SETS.items():
    print(f"  {name:<15} ({len(feats)} features)")


#%% A4) HELPER FUNCTIONS

def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


def build_valid_mask(feature_names):
    """Pixels without NaN and without nodata in ALL variables + target."""
    mask = ~np.isnan(rasters[TARGET])
    mask &= ~_is_nodata(rasters[TARGET], nodata_map.get(TARGET))
    for name in feature_names:
        mask &= ~np.isnan(rasters[name])
        mask &= ~_is_nodata(rasters[name], nodata_map.get(name))
    return mask


def extract_pixels(block_set, valid_mask, feature_names):
    """Extracts X, y and coords of the pixels inside block_set with valid data."""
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
    """Reconstruct pixel-level fold indices with Chebyshev buffer (matches 04)."""
    br_tr = coords_train[:, 0] // block_size_px
    bc_tr = coords_train[:, 1] // block_size_px

    r0, c0 = int(coords_train[:, 0].min()), int(coords_train[:, 1].min())
    H = int(coords_train[:, 0].max() - r0 + 1)
    W = int(coords_train[:, 1].max() - c0 + 1)

    folds = []
    for fold_idx, fd in enumerate(fold_data.values(), start=1):
        val_mask = np.array(
            [(int(r), int(c)) in fd["val_blocks_set"]
             for r, c in zip(br_tr, bc_tr)], dtype=bool
        )
        # Chebyshev buffer (same as 04 and 05b)
        val_grid = np.zeros((H, W), dtype=bool)
        r_loc = (coords_train[:, 0] - r0).astype(int)
        c_loc = (coords_train[:, 1] - c0).astype(int)
        val_grid[r_loc[val_mask], c_loc[val_mask]] = True
        struct = np.ones((2 * buffer_px + 1, 2 * buffer_px + 1), dtype=bool)
        buf_grid = binary_dilation(val_grid, structure=struct)
        in_buffer = buf_grid[r_loc, c_loc]
        buffer_only = in_buffer & ~val_mask
        train_fold = ~val_mask & ~in_buffer

        folds.append({
            "fold":      fold_idx,
            "train_idx": np.where(train_fold)[0],
            "val_idx":   np.where(val_mask)[0],
            "n_train":   int(train_fold.sum()),
            "n_val":     int(val_mask.sum()),
            "n_buffer":  int(buffer_only.sum()),
        })
    return folds


#%% A5) TRAINING LOOP

comparison_rows = []

for model_name, feature_names in FEATURE_SETS.items():

    print("\n" + "="*65)
    print(f"MODEL: {model_name}  ({len(feature_names)} features)")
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
    print(f"\nTraining pixels  : {len(y_train):,}")
    print(f"Test pixels      : {len(y_test):,}")

    print(f"\nAssigning pixel indices to the {n_folds} folds ...")
    folds = assign_fold_indices(coords_train)

    print(f"\nCross-validation — {n_folds} folds:")
    cv_rows = []

    for fd in folds:
        t_fold = time.time()
        print(f"  Fold {fd['fold']}/{n_folds}  "
              f"train={fd['n_train']:,} px ... ", end="", flush=True)

        rf_cv = RandomForestRegressor(**{**best_hyperparams, "oob_score": False, "n_jobs": 1})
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

    print(f"\n  Mean CV -> "
          f"MAE={cv_mean['MAE']:.4f}±{cv_std['MAE']:.4f}  "
          f"RMSE={cv_mean['RMSE']:.4f}±{cv_std['RMSE']:.4f}  "
          f"R²={cv_mean['R2']:.4f}±{cv_std['R2']:.4f}")

    cv_df.to_csv(model_dir / "cv_results.csv")

    print(f"\nTraining final model (n_estimators={best_hyperparams['n_estimators']}) ...")
    t0 = time.time()
    rf_final = RandomForestRegressor(**{**best_hyperparams, "n_jobs": 1})
    rf_final.fit(X_train, y_train)
    print(f"  Done in {time.time() - t0:.0f}s  |  OOB R²: {rf_final.oob_score_:.4f}")

    y_pred_test  = rf_final.predict(X_test)
    metrics_test = compute_metrics(y_test, y_pred_test)
    print(f"\nPerformance on the TEST holdout:")
    print(f"  MAE  = {metrics_test['MAE']:.4f} °C")
    print(f"  RMSE = {metrics_test['RMSE']:.4f} °C")
    print(f"  R²   = {metrics_test['R2']:.4f}")

    # Save model
    with open(model_dir / "rf_model.pkl", "wb") as f:
        pickle.dump(rf_final, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Save pixel arrays — includes everything the plots need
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

    print(f"\nArtifacts saved -> {model_dir}")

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

# Save CSV with the single-model results
comp_df = pd.DataFrame(comparison_rows).set_index("model")
comp_df.to_csv(OUT_DIR / f"{MODEL_NAME}_results.csv", index=True)

print("\n" + "="*65)
print("PART A COMPLETE")
print("="*65)
print(f"\n{MODEL_NAME} model trained successfully.")
print(f"\nNext step -> run PART B to generate the plots")
print("="*65 + "\n")

#%%
# =============================================================================
# ██████████████████████████████████████████████████████████████████████████████
# PART B — PLOTS
# Can be run on its own at any time — independent of Part A.
# Loads rf_model.pkl, pixel_arrays.pkl and comparison.csv from the saved pickles.
# To run only this part in Spyder: select cell B1 and press
# Ctrl+Enter to run from here.
# ██████████████████████████████████████████████████████████████████████████████
# =============================================================================
#%% B1) LOAD SAVED ARTIFACTS

import sys, pickle, gc, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import OUTPUT_DIR, SEED, LABELS_SHORT, MODEL_PREDICTORS

np.random.seed(SEED)

def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    r2   = float(1 - np.sum((y_true - y_pred)**2)
                       / np.sum((y_true - y_true.mean())**2))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}

print("\n" + "="*65)
print("06 — PART B: PLOTS — UHI São Paulo")
print("="*65)

# Reload OUT_DIR and MODELS in case Part B is run on its own
OUT_DIR = OUTPUT_DIR / "2_random_forest"
MODELS  = [MODEL_NAME]

# Load results CSV
comp_df = pd.read_csv(OUT_DIR / f"{MODEL_NAME}_results.csv",
                      index_col="model")

print(f"\nResults CSV loaded.")
print(f"  Model: {comp_df.index[0]} ({comp_df.iloc[0]['n_features']:.0f} features)")


#%% B2) PLOTS PER MODEL

for model_name in MODELS:

    print(f"\n--- Generating plots: {model_name} ---")

    model_dir = OUT_DIR / model_name

    # Load pixel_arrays and rf_model
    with open(model_dir / "pixel_arrays.pkl", "rb") as f:
        pa = pickle.load(f)
    with open(model_dir / "rf_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    feature_names = pa["feature_names"]
    y_test        = pa["y_test"]
    y_pred_test   = pa["y_pred_test"]
    metrics_test  = compute_metrics(y_test, y_pred_test)   # recomputed — compatible with old pickles

    # ── Plot 1 — Feature importance (MDI) ────────────────────────────
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)
    labels      = [LABELS_SHORT.get(f, f)
                   for f in np.array(feature_names)[indices]]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.38 * len(feature_names))))
    bars = ax.barh(range(len(indices)), importances[indices],
                   color="steelblue", alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Importance (MDI — Mean Decrease Impurity)", fontsize=9)
    ax.set_title(f"Feature Importance — {model_name}", fontweight="bold")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlim(0, importances.max() * 1.18)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    plt.savefig(model_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"  feature_importance.png saved")

    # ── Plot 2 — Predicted vs observed scatter ────────────────────────────
    rng  = np.random.default_rng(SEED)
    n    = len(y_test)
    idx  = rng.choice(n, min(n, 80_000), replace=False) if n > 80_000 else np.arange(n)
    vmin = min(y_test.min(), y_pred_test.min())
    vmax = max(y_test.max(), y_pred_test.max())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test[idx], y_pred_test[idx],
               alpha=0.07, s=1.5, color="steelblue", rasterized=True)
    ax.plot([vmin, vmax], [vmin, vmax], "r--", linewidth=1.2, label="1:1")
    ax.set_xlabel("Observed LST (°C)", fontsize=10)
    ax.set_ylabel("Predicted LST (°C)",   fontsize=10)
    ax.set_title(
        f"{model_name} — Test holdout\n"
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
    print(f"  scatter_pred_vs_obs.png saved")

    del pa, rf_model
    gc.collect()


#%% B3) FINAL SUMMARY

print("\n" + "="*65)
print("SUMMARY — 06_rf_final_model.py")
print("="*65)
print(f"\n{MODEL_NAME} model trained and plots generated.")
print(f"\nArtifacts -> outputs/2_random_forest/{MODEL_NAME}/")
print(f"  rf_model.pkl")
print(f"  pixel_arrays.pkl")
print(f"  cv_results.csv")
print(f"  feature_importance.png")
print(f"  scatter_pred_vs_obs.png")
print(f"\nNext step -> 07_shap_field.py")
print("="*65 + "\n")

# %%
