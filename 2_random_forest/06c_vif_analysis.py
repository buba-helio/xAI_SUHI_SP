# -*- coding: utf-8 -*-
"""
06c_vif_analysis.py — UHI São Paulo
===========================================
Computation of the Variance Inflation Factor (VIF) for all
predictor variables of the model (config.MODEL_PREDICTORS) — detects multicollinearity
across the features.

VIF_j = 1 / (1 - R²_j)

Where R²_j is the R² of the regression of X_j against all other variables.

Interpretation:
  VIF = 1     -> no collinearity
  1 < VIF < 5 -> low (acceptable)
  5 ≤ VIF < 10 -> moderate (investigate)
  VIF ≥ 10    -> 🔴 high (severe multicollinearity)

For Random Forest, VIFs up to ~20 are tolerable, but very high VIFs
can distort MDI importance and the stability of SHAP coefficients.

Prerequisite:
    outputs/2_random_forest/checkpoint_step4.pkl

Outputs -> outputs/2_random_forest/
    vif_results.csv       -- VIF for each variable (descending order)
    vif_barplot.png       -- bar chart with VIF=5 and VIF=10 thresholds

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pickle
import time

from config import OUTPUT_DIR, SEED, LABELS_SHORT, MODEL_PREDICTORS

np.random.seed(SEED)

print("\n" + "="*65)
print("06c — VIF (Variance Inflation Factor) — UHI São Paulo")
print("="*65)

# ── Modelling predictors (config.MODEL_PREDICTORS) ─────────────────────────
FEATURES = MODEL_PREDICTORS

OUT_DIR = OUTPUT_DIR / "2_random_forest"
CHECKPOINT = OUT_DIR / "checkpoint_step4.pkl"
N_SUBSAMPLE = 200_000   

#%% 1) LOAD RASTERS FROM THE CHECKPOINT

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"\n  Checkpoint not found: {CHECKPOINT}\n"
        "  Run 04_CVblocks_TrainTestSplit.py first"
    )

print(f"\nLoading checkpoint ...")
t0 = time.time()
with open(CHECKPOINT, "rb") as f:
    ck = pickle.load(f)
print(f"  Loaded in {time.time() - t0:.1f}s")

rasters    = ck["rasters"]
nodata_map = ck["nodata_map"]
sp_mask    = ck["sp_mask"]

#%% 2) EXTRACT VALID PIXELS

print("\nExtracting valid SP pixels ...")

def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd

valid_mask = np.ones(sp_mask.shape, dtype=bool)
for name in FEATURES:
    valid_mask &= ~np.isnan(rasters[name])
    valid_mask &= ~_is_nodata(rasters[name], nodata_map.get(name))

master = sp_mask & valid_mask
rows, cols = np.where(master)
print(f"  Valid pixels: {len(rows):,}")

# DataFrame
data_dict = {name: rasters[name][rows, cols] for name in FEATURES}
df = pd.DataFrame(data_dict, dtype="float32")

#  Subsample for VIF computation 
rng = np.random.default_rng(SEED)
if len(df) > N_SUBSAMPLE:
    idx_sample = rng.choice(len(df), N_SUBSAMPLE, replace=False)
    df_sample = df.iloc[idx_sample].copy()
else:
    df_sample = df.copy()

print(f"  VIF subsample  : {len(df_sample):,} pixels")

del rows, cols, master, valid_mask, df
import gc; gc.collect()

#%% 3) COMPUTE VIF FOR EACH VARIABLE

print("\n" + "-"*65)
print("Computing VIF (linear regression of each feature vs the others) ...")
print("-"*65)

def compute_vif(df, features):
    """Returns a DataFrame with VIF for each feature."""
    vif_data = pd.DataFrame({"feature": features})
    vif_values = []

    for i, feat in enumerate(features):
        t_feat = time.time()

        # X: all features except the current one
        X_others = df[features].drop(columns=feat).values
        y = df[feat].values

        # Linear regression
        reg = LinearRegression()
        reg.fit(X_others, y)
        r2 = reg.score(X_others, y)

        vif = 1.0 / (1.0 - r2) if r2 < 1.0 else float("inf")
        vif_values.append(vif)

        elapsed = time.time() - t_feat
        print(f"  {i+1:>2}/{len(features)}  {feat:<22}  R²={r2:>.4f}  "
              f"VIF={vif:>8.2f}  ({elapsed:.1f}s)")

    vif_data["VIF"] = vif_values
    vif_data["R2"]  = [1 - 1/v for v in vif_values]
    return vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)

vif_df = compute_vif(df_sample, FEATURES)

#%% 4) CLASSIFY AND DISPLAY RESULTS

def classify_vif(vif):
    if vif < 1.5:
        return "✅ Very low"
    elif vif < 5:
        return "✅ Acceptable"
    elif vif < 10:
        return "🟡 Moderate"
    else:
        return "🔴 High"

vif_df["Classification"] = vif_df["VIF"].apply(classify_vif)
vif_df["VIF_round"]     = vif_df["VIF"].round(2)
vif_df["Label"]        = vif_df["feature"].map(LABELS_SHORT)

print("\n" + "-"*65)
print("RESULTS — VIF (sorted from highest to lowest)")
print("-"*65)
print(f"  {'#':>3}  {'Variable':<22} {'Label':<18} {'VIF':>8} {'Classification':<20}")
print("-" * 75)
for i, (_, row) in enumerate(vif_df.iterrows(), start=1):
    print(f"  {i:>3}  {row['feature']:<22} {row['Label']:<18} "
          f"{row['VIF']:>8.2f} {row['Classification']:<20}")
print("-" * 75)

# Statistics
n_high   = (vif_df["VIF"] >= 10).sum()
n_mod    = ((vif_df["VIF"] >= 5) & (vif_df["VIF"] < 10)).sum()
n_low    = (vif_df["VIF"] < 5).sum()
max_vif  = vif_df["VIF"].max()
max_var  = vif_df.loc[vif_df["VIF"].idxmax(), "Label"]

print(f"\n  Summary:")
print(f"    🔴 High (VIF ≥ 10)     : {n_high} variable(s)")
print(f"    🟡 Moderate (5-10)    : {n_mod} variable(s)")
print(f"    ✅ Acceptable (< 5)    : {n_low} variable(s)")
print(f"    📈 Highest VIF        : {max_var} ({max_vif:.2f})")

#%% 5) SAVE CSV

vif_df[["feature", "Label", "VIF", "R2", "Classification"]].to_csv(
    OUT_DIR / "vif_results.csv", index=False, float_format="%.4f"
)
print(f"\n  Saved: vif_results.csv")

#%% 6) BAR CHART

print("\nGenerating VIF barplot ...")

fig, ax = plt.subplots(figsize=(10, 6))

# Sort from highest to lowest (already sorted)
labels = [LABELS_SHORT.get(f, f) for f in vif_df["feature"]]
vif_vals = vif_df["VIF"].values
colors_bar = ["#d73027" if v >= 10 else "#fdae61" if v >= 5 else "#1a9850"
              for v in vif_vals]

bars = ax.barh(range(len(vif_vals)), vif_vals, color=colors_bar,
               edgecolor="white", linewidth=0.5, height=0.7)
ax.set_yticks(range(len(vif_vals)))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("VIF (Variance Inflation Factor)", fontsize=10)

# Linhas de threshold
ax.axvline(x=5,  color="orange", linestyle="--", linewidth=1.2,
           alpha=0.7, label="VIF = 5 (moderate)")
ax.axvline(x=10, color="red",    linestyle="--", linewidth=1.2,
           alpha=0.7, label="VIF = 10 (high)")

# Annotate values on the bars
for bar, vif_val in zip(bars, vif_vals):
    label = f"{vif_val:.1f}" if vif_val < 100 else f"{vif_val:.0f}"
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            label, va="center", fontsize=8, fontweight="bold")

ax.set_xlim(0, max(vif_vals) * 1.2)
ax.legend(fontsize=9, loc="lower right")
ax.set_title(
    "VIF (Variance Inflation Factor) — Predictor Variables\n"
    "Green = acceptable  |  Orange = moderate  |  Red = high",
    fontweight="bold", fontsize=11
)
ax.grid(axis="x", alpha=0.3, linewidth=0.5)
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(OUT_DIR / "vif_barplot.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close()
print(f"  Saved: vif_barplot.png")

#%% 7) SUGGESTION — candidate variables for removal

print("\n" + "-"*65)
print("SUGGESTION — multicollinearity analysis")
print("-"*65)

vif_high = vif_df[vif_df["VIF"] >= 10]
if len(vif_high) > 0:
    print(f"\n  Variables with VIF ≥ 10 (high multicollinearity):")
    for _, row in vif_high.iterrows():
        print(f"    • {row['Label']:<18} (VIF={row['VIF']:.2f})")
    print(f"\n  -> Consider removing or grouping some of these variables")
    print(f"    before interpreting SHAP importance, because high VIF")
    print(f"    can mask the individual contribution in the model.")
else:
    print(f"\n  ✅ No variable with VIF ≥ 10.")
    print(f"     Multicollinearity is at an acceptable level for RF.")

#%% 8) FINAL SUMMARY

print("\n" + "="*65)
print("SUMMARY — 06c_vif_analysis.py")
print("="*65)
print(f"\nVariables          : {len(FEATURES)}")
print(f"Sampled pixels     : {len(df_sample):,}")
print(f"Method             : 1/(1-R²) via linear regression")
print(f"\nArtifacts saved in: {OUT_DIR}")
print(f"  vif_results.csv")
print(f"  vif_barplot.png")
print("="*65 + "\n")
