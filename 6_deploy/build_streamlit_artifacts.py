# -*- coding: utf-8 -*-
"""
build_streamlit_artifacts.py — prepare the artifacts the Streamlit app ships
============================================================================
The explorer is deployed on a free tier with ~1 GB of RAM, while the research
artifacts assume a workstation:

  * rf_model.pkl          300 trees, 1.87 GB on disk, ~2.1 GB resident
  * checkpoint_step4.pkl  10 full-size feature rasters, ~420 MB resident

Neither fits. This script derives two drop-in replacements:

  * rf_model_<N>.pkl(.z)  the first N trees of the research forest. The trees
                          are not retrained, so a pixel's prediction stays
                          comparable to the 300-tree forest (measured: R2
                          0.8871 vs 0.8878, mean |diff| 0.087 degC).
  * features_urban.npz    the eight feature values of every explained urban
                          pixel, in the SAME order as coords_latlon.npy, so
                          the area panel needs no rasters at all (~36 MB
                          instead of 420 MB).

Ordering is the subtle part: both arrays are aligned to `load_core()`'s
validity mask (finite LST and finite SHAP), so the app can index them
positionally with the same boolean mask it already computes.

Run from the project root:
    python 6_deploy/build_streamlit_artifacts.py
"""

import copy
import gc
import lzma
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OUTPUT_DIR, MODEL_NAME, RF_N_ESTIMATORS_STREAMLIT

SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"
RF_DIR = OUTPUT_DIR / "2_random_forest" / MODEL_NAME
CHECKPOINT = OUTPUT_DIR / "2_random_forest" / "checkpoint_step4.pkl"

SHAP_NPZ = SHAP_DIR / f"shap_full_urban_{MODEL_NAME}.npz"
COORDS_NPY = SHAP_DIR / "coords_latlon.npy"
FEATURES_NPZ = SHAP_DIR / "features_urban.npz"
MODEL_OUT = RF_DIR / f"rf_model_{RF_N_ESTIMATORS_STREAMLIT}.pkl"


def _mb(path):
    return path.stat().st_size / 1024 ** 2


def build_features():
    """Feature values of the explained pixels, aligned to coords_latlon.npy."""
    if FEATURES_NPZ.exists():
        print(f"[features] {FEATURES_NPZ.name} exists ({_mb(FEATURES_NPZ):.1f} MB) — skipping")
        return

    print("[features] loading shap field ...")
    with np.load(SHAP_NPZ) as d:
        shap_vals = d["shap_vals"]
        lst = d["lst"]
        rows = d["rows"].astype("int64")
        cols = d["cols"].astype("int64")
        feat_names = [str(f) for f in d["feature_names"]]

    # Same mask load_core() applies before handing coords to the app.
    valid = np.isfinite(lst) & np.isfinite(shap_vals).all(axis=1)
    print(f"[features] {len(valid):,} pixels, {int((~valid).sum()):,} dropped as invalid")
    rows, cols = rows[valid], cols[valid]
    del shap_vals, lst
    gc.collect()

    # coords_latlon.npy is stored UNFILTERED (one row per npz pixel); the app
    # applies the same mask at load time, which keeps its order identical to X.
    n_coords = len(np.load(COORDS_NPY, mmap_mode="r"))
    if n_coords != len(valid):
        raise SystemExit(
            f"coords_latlon.npy has {n_coords:,} rows but the shap field has "
            f"{len(valid):,} pixels — the overlay step is stale, regenerate it.")

    print("[features] loading rasters from checkpoint ...")
    with open(CHECKPOINT, "rb") as f:
        rasters = pickle.load(f)["rasters"]

    missing = [f for f in feat_names if f not in rasters]
    if missing:
        raise SystemExit(f"feature(s) absent from the checkpoint: {missing}")

    X = np.column_stack(
        [np.asarray(rasters[fn], dtype="float32")[rows, cols] for fn in feat_names]
    )
    del rasters
    gc.collect()

    if X.shape != (len(rows), len(feat_names)):
        raise SystemExit(f"unexpected feature matrix shape {X.shape}")

    np.savez_compressed(FEATURES_NPZ, X=X, feature_names=np.array(feat_names))
    print(f"[features] wrote {FEATURES_NPZ.name}  {X.shape}  {_mb(FEATURES_NPZ):.1f} MB")


def build_model():
    """First N estimators of the research forest, plus a zlib-compressed copy."""
    n_tree = RF_N_ESTIMATORS_STREAMLIT
    if MODEL_OUT.exists():
        print(f"[model] {MODEL_OUT.name} exists ({_mb(MODEL_OUT):.1f} MB) — skipping")
    else:
        print("[model] loading the research forest ...")
        with open(RF_DIR / "rf_model.pkl", "rb") as f:
            full = pickle.load(f)

        total = len(full.estimators_)
        if n_tree >= total:
            raise SystemExit(f"asked for {n_tree} trees but the forest has only {total}")

        light = copy.copy(full)
        light.estimators_ = full.estimators_[:n_tree]
        light.n_estimators = n_tree
        del full
        gc.collect()

        with open(MODEL_OUT, "wb") as f:
            pickle.dump(light, f, protocol=pickle.HIGHEST_PROTOCOL)
        del light
        gc.collect()
        print(f"[model] wrote {MODEL_OUT.name}  {_mb(MODEL_OUT):.1f} MB")

    packed = MODEL_OUT.with_suffix(".pkl.xz")
    if not packed.exists():
        print("[model] compressing with LZMA (one-off, ~3 min) ...")
        with open(MODEL_OUT, "rb") as f:
            blob = f.read()
        with open(packed, "wb") as f:
            f.write(lzma.compress(blob, format=lzma.FORMAT_XZ, preset=6))
        del blob
        gc.collect()
        print(f"[model] wrote {packed.name}  {_mb(packed):.1f} MB "
              f"({_mb(packed) / 1024:.1f} MiB — GitHub caps files at 100 MiB)")


def verify():
    """Cheap end-to-end check: the light model agrees with the research one."""
    print("\n[verify] predictions from the two forests on real urban pixels")
    with open(RF_DIR / "rf_model.pkl", "rb") as f:
        full = pickle.load(f)
    with open(MODEL_OUT, "rb") as f:
        light = pickle.load(f)

    with np.load(FEATURES_NPZ) as d:
        X = d["X"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(20_000, len(X)), replace=False)

    p_full = full.predict(X[idx])
    p_light = light.predict(X[idx])
    diff = np.abs(p_full - p_light)
    print(f"  trees {len(light.estimators_)} vs {len(full.estimators_)}: "
          f"mean|diff| {diff.mean():.4f} degC  p99 {np.percentile(diff, 99):.4f}  "
          f"max {diff.max():.4f}")
    print(f"  feature matrix {X.shape}, all finite: {bool(np.isfinite(X).all())}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    build_features()
    build_model()
    verify()
    print("\nDone.")
