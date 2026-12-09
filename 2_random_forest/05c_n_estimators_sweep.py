# -*- coding: utf-8 -*-
"""
05c_n_estimators_sweep.py — UHI São Paulo
==========================================
Number-of-trees curve for the final Random Forest.

n_estimators is not a tuning dimension: adding trees cannot make the model
worse, it only costs time. This script answers a budget question — at which
point does the CV error stop improving measurably — keeping every other
hyperparameter at the values selected by 05 (best_hyperparams.pkl).


Prerequisite:
    outputs/2_random_forest/checkpoint_step4.pkl   (04)
    outputs/2_random_forest/best_hyperparams.pkl   (05)

Outputs -> outputs/2_random_forest/
    n_estimators_sweep.csv           -- one row per rung (mean over folds)
    n_estimators_sweep_perfold.csv   -- one row per (rung, fold)


Set COMPUTE_OOB = False to cut about a third. Set SMOKE_TEST = True to
validate the script in about ten seconds (3 rungs, 1 fold, small subsample).

After choosing a value, update "n_estimators" in best_hyperparams.pkl (05
prints the file contents, so it can be edited the same way as MANUAL_CHOICE).
Keep N_ESTIMATORS_SHAP in 07_shap_field.py at least equal to the chosen value —
that script truncates the forest before explaining it.

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import gc
import pickle
import time
from pathlib import Path

# ── Allow importing config.py from the project root ─────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.ndimage import binary_dilation

from config import OUTPUT_DIR, SEED, MODEL_PREDICTORS

np.random.seed(SEED)


# =============================================================================
# PARAMETERS
# =============================================================================

LADDER = [50, 100, 200, 300, 400, 500, 750, 1000]

SMOKE_TEST = False        # True -> 3 rungs, 1 fold, small pixel sample
SMOKE_LADDER = [50, 100, 200]   # >= 3 rungs so the elbow heuristic is exercised
SMOKE_N_PIXELS = 150_000

COMPUTE_OOB = True        # OOB R2 is free per fit but costs an extra pass
MEMORY_WARN_GB = 8.0      # warn when the estimated pickle size exceeds this

if SMOKE_TEST:
    LADDER = list(SMOKE_LADDER)



print("\n" + "=" * 65)
print("05c — N_ESTIMATORS SWEEP — UHI São Paulo")
print("=" * 65)


# =============================================================================
#%% 1) LOAD CHECKPOINT AND SELECTED HYPERPARAMETERS
# =============================================================================

OUT_DIR    = OUTPUT_DIR / "2_random_forest"
CHECKPOINT = OUT_DIR / "checkpoint_step4.pkl"
HYPERPARAMS_PATH = OUT_DIR / "best_hyperparams.pkl"

for _p in (CHECKPOINT, HYPERPARAMS_PATH):
    if not _p.exists():
        raise FileNotFoundError(
            f"\n  Not found: {_p}\n"
            "  Run 04_CVblocks_TrainTestSplit.py and "
            "05_rf_hyperparameter_tuning.py first."
        )

print(f"\nLoading checkpoint: {CHECKPOINT.name} ...")
t0 = time.time()
with open(CHECKPOINT, "rb") as f:
    ck = pickle.load(f)

rasters          = ck["rasters"]
nodata_map       = ck["nodata_map"]
sp_mask          = ck["sp_mask"]
block_size_px    = ck["block_size_px"]
buffer_px        = ck["buffer_px"]
train_blocks_set = ck["train_blocks_set"]
fold_data        = ck["fold_data"]
BLOCK_SIZE_M     = ck["BLOCK_SIZE_M"]
BUFFER_SIZE_M    = ck["BUFFER_SIZE_M"]
n_folds_ck       = len(fold_data)
print(f"  Loaded in {time.time() - t0:.1f}s")

with open(HYPERPARAMS_PATH, "rb") as f:
    best_hyperparams = pickle.load(f)

# Everything except the tree count is frozen at the values selected by 05.
_FIXED_KEYS = ("n_estimators", "n_jobs", "random_state", "oob_score", "warm_start")
BASE_PARAMS = {
    k: v for k, v in best_hyperparams.items() if k not in _FIXED_KEYS
}

print(f"\n  Frozen hyperparameters (from 05): {BASE_PARAMS}")
print(f"  Ladder           : {LADDER}")
print(f"  Blocks           : {BLOCK_SIZE_M} m | Buffer: {BUFFER_SIZE_M} m")
print(f"  CV folds         : {n_folds_ck}  (defined in script 04)")
if SMOKE_TEST:
    print("  *** SMOKE TEST — results are indicative only ***")


# =============================================================================
#%% 2) EXTRACT TRAINING PIXELS (same universe as 05)
# =============================================================================

TARGET = "LST"
FEATURES = MODEL_PREDICTORS


def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


print("\nBuilding valid-data mask ...")

valid_mask = ~np.isnan(rasters[TARGET])
valid_mask &= ~_is_nodata(rasters[TARGET], nodata_map.get(TARGET))
for name in FEATURES:
    valid_mask &= ~np.isnan(rasters[name])
    valid_mask &= ~_is_nodata(rasters[name], nodata_map.get(name))

master = sp_mask & valid_mask
rows_all, cols_all = np.where(master)
br_all = rows_all // block_size_px
bc_all = cols_all // block_size_px

in_train = np.array(
    [(int(r), int(c)) in train_blocks_set for r, c in zip(br_all, bc_all)],
    dtype=bool
)
rows_tr = rows_all[in_train]
cols_tr = cols_all[in_train]

del rows_all, cols_all, br_all, bc_all, in_train

X_train = np.column_stack(
    [rasters[n][rows_tr, cols_tr] for n in FEATURES]
).astype("float32")
y_train = rasters[TARGET][rows_tr, cols_tr].astype("float32")
coords_train = np.column_stack([rows_tr, cols_tr]).astype("int32")
del rows_tr, cols_tr

print(f"  Train pool pixels : {len(y_train):,}")
print(f"  X_train shape     : {X_train.shape}")


# =============================================================================
#%% 3) RECONSTRUCT PER-FOLD INDICES (identical to 05)
# =============================================================================

print("\nReconstructing per-fold pixel indices (Chebyshev buffer) ...")

br_tr = coords_train[:, 0] // block_size_px
bc_tr = coords_train[:, 1] // block_size_px

r0 = coords_train[:, 0].min()
c0 = coords_train[:, 1].min()
H  = int(coords_train[:, 0].max() - r0 + 1)
W  = int(coords_train[:, 1].max() - c0 + 1)
r_loc = (coords_train[:, 0] - r0).astype(int)
c_loc = (coords_train[:, 1] - c0).astype(int)

folds = []
for fold_idx, fd in enumerate(fold_data.values(), start=1):
    if SMOKE_TEST and fold_idx > 1:
        break

    val_blocks_set = fd["val_blocks_set"]
    val_mask = np.array(
        [(int(r), int(c)) in val_blocks_set
         for r, c in zip(br_tr, bc_tr)], dtype=bool
    )

    val_grid = np.zeros((H, W), dtype=bool)
    val_grid[r_loc[val_mask], c_loc[val_mask]] = True
    struct = np.ones((2 * buffer_px + 1, 2 * buffer_px + 1), dtype=bool)
    buf_grid = binary_dilation(val_grid, structure=struct)
    in_buffer = buf_grid[r_loc, c_loc]
    train_fold = ~val_mask & ~in_buffer

    folds.append({
        "fold":      fold_idx,
        "train_idx": np.where(train_fold)[0],
        "val_idx":   np.where(val_mask)[0],
        "n_train":   int(train_fold.sum()),
        "n_val":     int(val_mask.sum()),
    })
    print(f"  Fold {fold_idx} | train={folds[-1]['n_train']:>8,} | "
          f"val={folds[-1]['n_val']:>7,}")

del br_tr, bc_tr, r_loc, c_loc


# =============================================================================
#%% 4) SMOKE-TEST PIXEL SUBSAMPLE
# =============================================================================

if SMOKE_TEST:
    rng = np.random.default_rng(SEED)
    n_smoke = min(SMOKE_N_PIXELS, len(y_train))
    keep = np.sort(rng.choice(len(y_train), size=n_smoke, replace=False))
    keep_set = np.zeros(len(y_train), dtype=bool)
    keep_set[keep] = True

    remap = -np.ones(len(y_train), dtype=np.int64)
    remap[keep] = np.arange(len(keep))

    X_train = X_train[keep]
    y_train = y_train[keep]

    for fd in folds:
        fd["train_idx"] = remap[fd["train_idx"][keep_set[fd["train_idx"]]]]
        fd["val_idx"]   = remap[fd["val_idx"][keep_set[fd["val_idx"]]]]
        fd["n_train"]   = int(len(fd["train_idx"]))
        fd["n_val"]     = int(len(fd["val_idx"]))

    print(f"\n  Smoke sample      : {len(y_train):,} px")
    for fd in folds:
        print(f"  Fold {fd['fold']} | train={fd['n_train']:>8,} | "
              f"val={fd['n_val']:>7,}")


# =============================================================================
#%% 5) GROW THE FOREST ALONG THE LADDER
# =============================================================================

def _node_count(rf):
    return int(sum(t.tree_.node_count for t in rf.estimators_))


def _model_size_gb(rf):
    """Rough pickle size: ~64 B per node (arrays) + 8 B (values)."""
    return _node_count(rf) * 72 / 1024**3


print(f"\nGrowing the forest: {LADDER}")
print(f"  OOB computed     : {COMPUTE_OOB}")
print("-" * 65)

per_fold_rows = []
t_total = time.time()

for fd in folds:
    print(f"\n  --- Fold {fd['fold']}/{len(folds)} ---")

    # Kept in the same dtype/order across fits: warm_start requires it
    X_tr, y_tr = X_train[fd["train_idx"]], y_train[fd["train_idx"]]
    X_va, y_va = X_train[fd["val_idx"]], y_train[fd["val_idx"]]

    rf = RandomForestRegressor(
        warm_start   = True,
        oob_score    = COMPUTE_OOB,
        n_jobs       = -1,
        random_state = SEED,
        n_estimators = LADDER[0],
        **BASE_PARAMS,
    )

    for n in LADDER:
        t_rung = time.time()
        rf.set_params(n_estimators=n)
        rf.fit(X_tr, y_tr)

        y_pred = rf.predict(X_va)
        rmse = float(np.sqrt(mean_squared_error(y_va, y_pred)))
        mae  = float(np.mean(np.abs(y_va - y_pred)))
        r2   = float(1 - np.sum((y_va - y_pred) ** 2)
                       / np.sum((y_va - y_va.mean()) ** 2))

        oob_r2 = float(rf.oob_score_) if COMPUTE_OOB else np.nan
        oob_rmse = np.nan
        if COMPUTE_OOB:
            # oob_prediction_ is (n, 1) on recent sklearn, (n,) on older ones
            oob_pred = np.ravel(rf.oob_prediction_)
            ok = np.isfinite(oob_pred)
            if ok.any():
                oob_rmse = float(np.sqrt(np.mean((y_tr[ok] - oob_pred[ok]) ** 2)))

        per_fold_rows.append({
            "n_estimators": n,
            "fold":         fd["fold"],
            "n_train":      len(y_tr),
            "n_val":        len(y_va),
            "cv_rmse_c":    round(rmse, 6),
            "cv_mae_c":     round(mae, 6),
            "cv_r2":        round(r2, 6),
            "oob_r2":       round(oob_r2, 6) if np.isfinite(oob_r2) else np.nan,
            "oob_rmse_c":   round(oob_rmse, 6) if np.isfinite(oob_rmse) else np.nan,
            "n_nodes":      _node_count(rf),
            "est_size_gb":  round(_model_size_gb(rf), 3),
            "rung_time_s":  round(time.time() - t_rung, 1),
        })

        print(f"    n={n:<5} RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  "
              f"OOB_R2={oob_r2:.4f}  nodes={_node_count(rf):>9,}  "
              f"~{_model_size_gb(rf):.2f} GB  ({time.time() - t_rung:.0f}s)")

        del y_pred
        gc.collect()

    del rf, X_tr, y_tr, X_va, y_va
    gc.collect()

print("-" * 65)
print(f"Ladder finished in {(time.time() - t_total) / 60:.1f} min")


# =============================================================================
#%% 6) AGGREGATE + PAIRED DELTAS AGAINST THE LARGEST RUNG
# =============================================================================

perfold_df = pd.DataFrame(per_fold_rows)
perfold_df.to_csv(OUT_DIR / "n_estimators_sweep_perfold.csv", index=False)

REF = max(LADDER)
ref_rmse = (
    perfold_df[perfold_df["n_estimators"] == REF]
    .set_index("fold")["cv_rmse_c"]
)

agg = (perfold_df.groupby("n_estimators", as_index=False)
       .agg(n_folds       = ("fold", "nunique"),
            cv_rmse_mean  = ("cv_rmse_c", "mean"),
            cv_rmse_std   = ("cv_rmse_c", "std"),
            cv_mae_mean   = ("cv_mae_c", "mean"),
            cv_r2_mean    = ("cv_r2", "mean"),
            cv_r2_std     = ("cv_r2", "std"),
            oob_r2_mean   = ("oob_r2", "mean"),
            oob_rmse_mean = ("oob_rmse_c", "mean"),
            n_nodes       = ("n_nodes", "max"),
            est_size_gb   = ("est_size_gb", "max"),
            rung_time_s   = ("rung_time_s", "mean"))
       .sort_values("n_estimators")
       .reset_index(drop=True))

ok = ref_rmse.notna()
k_folds = int(ok.sum())

deltas, ses, pcts = [], [], []
for n in agg["n_estimators"]:
    if k_folds < 2:
        deltas.append(np.nan); ses.append(np.nan); pcts.append(np.nan)
        continue
    d = (perfold_df[perfold_df["n_estimators"] == n]
         .set_index("fold")["cv_rmse_c"] - ref_rmse).dropna()
    deltas.append(float(d.mean()))
    ses.append(float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan)
    ref_mean = float(ref_rmse.mean())
    pcts.append(float(d.mean() / ref_mean * 100) if ref_mean else np.nan)

agg["delta_vs_ref_c"]  = np.round(deltas, 6)
agg["delta_se_c"]      = np.round(ses, 6)
agg["delta_vs_ref_pct"] = np.round(pcts, 4)

# Error bars for the elbow figure: standard error of the mean across folds
agg["cv_rmse_sem"] = (agg["cv_rmse_std"] / np.sqrt(agg["n_folds"])).fillna(0.0)
agg["cv_r2_sem"]   = (agg["cv_r2_std"] / np.sqrt(agg["n_folds"])).fillna(0.0)

# Marginal gain of each rung over the previous one (positive = improvement)
agg["gain_vs_prev_c"] = np.round(
    -agg["cv_rmse_mean"].diff().fillna(0.0), 6
)

agg.to_csv(OUT_DIR / "n_estimators_sweep.csv", index=False)

print("\n" + "=" * 65)
print(f"RESULTS — reference rung = {REF} trees ({k_folds} fold(s))")
print("=" * 65)

show = agg[["n_estimators", "cv_rmse_mean", "cv_rmse_std", "oob_r2_mean",
            "delta_vs_ref_c", "delta_se_c", "delta_vs_ref_pct",
            "rung_time_s", "est_size_gb"]]
print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

if k_folds >= 2:
    print("\n  delta_vs_ref_c : mean paired per-fold difference in CV RMSE (n - "
          f"{REF}); negative = better")
    print("  delta_se_c     : standard error of that mean, across the folds")
    print("  Compare |delta| with the fold-to-fold spread in cv_rmse_std: a "
          "difference")
    print("  well inside one SD is not distinguishable from partition noise.")
else:
    print("\n  Single fold (smoke test): paired deltas are not computed.")

n_first = int(agg["n_estimators"].iloc[0])
total_gain = float(agg["cv_rmse_mean"].iloc[0] - agg["cv_rmse_mean"].iloc[-1])
print(f"\n  Marginal gain vs the previous rung (positive = lower RMSE):")
for _, r in agg.iterrows():
    if int(r["n_estimators"]) == n_first:
        continue
    share = (r["gain_vs_prev_c"] / total_gain * 100) if total_gain > 0 else np.nan
    extra = (f"  ({share:5.1f}% of the {n_first}->{REF} gain)"
             if np.isfinite(share) else "")
    print(f"    {int(r['n_estimators']):>5} trees : "
          f"{r['gain_vs_prev_c']:+.4f} °C{extra}")
print(f"    total {n_first}->{REF} : {total_gain:+.4f} °C")

worst = float(agg["est_size_gb"].max())
if worst > MEMORY_WARN_GB:
    print(f"\n  WARNING: estimated model size reaches {worst:.1f} GB at the top "
          f"of the ladder (limit {MEMORY_WARN_GB} GB).")
    print("  Trim LADDER, or accept the cost knowingly — every downstream script "
          "loads this pickle.")


# =============================================================================
#%% 7) ELBOW MARKER (heuristic, printed only — no figure is produced)
# =============================================================================


def _knee_index(x, y):
    """Index of the largest distance from the chord joining both endpoints.

    Computed on min-max normalised coordinates, so it is scale-free: the point
    where the curve stops dropping towards its asymptote.
    """
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    x1, y1, x2, y2 = xn[0], yn[0], xn[-1], yn[-1]
    dist = np.abs((y2 - y1) * xn - (x2 - x1) * yn + x2 * y1 - y2 * x1)
    return int(np.argmax(dist / np.hypot(y2 - y1, x2 - x1)))


if len(agg) >= 3:
    knee_n = int(agg["n_estimators"].iloc[
        _knee_index(agg["n_estimators"].to_numpy(dtype=float),
                    agg["cv_rmse_mean"].to_numpy(dtype=float))
    ])
    print(f"\n  Elbow (heuristic, max curvature): {knee_n} trees")
    print("  Heuristic marker only — no decision is applied.")
else:
    print("\n  Fewer than 3 rungs: the elbow heuristic needs at least 3.")


# =============================================================================
#%% 8) SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("SUMMARY — 05c_n_estimators_sweep.py")
print("=" * 65)
print(f"  Ladder           : {LADDER}")
print(f"  Reference rung   : {REF} trees")
print(f"  Folds            : {k_folds}")
print(f"  Best CV RMSE     : {agg['cv_rmse_mean'].min():.4f} °C "
      f"at n={int(agg.loc[agg['cv_rmse_mean'].idxmin(), 'n_estimators'])}")
print(f"\n  Artifacts saved in: {OUT_DIR}")
print("    n_estimators_sweep.csv")
print("    n_estimators_sweep_perfold.csv")

print("\n  Nothing was changed automatically. To apply a value, edit")
print(f"  {HYPERPARAMS_PATH}")
print('  and set "n_estimators" (currently '
      f'{best_hyperparams.get("n_estimators")}).')
print("  Then re-run 06 so rf_model.pkl is trained with the new count, and make")
print("  sure N_ESTIMATORS_SHAP in 07_shap_field.py is >= that value.")
print("=" * 65 + "\n")
