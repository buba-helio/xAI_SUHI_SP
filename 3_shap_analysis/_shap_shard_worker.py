# -*- coding: utf-8 -*-
"""
_shap_shard_worker.py — one forest shard, explained in its own process
=======================================================================
Spawned by 07_shap_field.py; never imported by the pipeline. It exists for two
reasons:

  * shap 0.46's tree kernel is single threaded, so the only way to use the
    other cores is to explain independent shards of the same fitted forest
    concurrently;
  * on Windows `multiprocessing` has no fork: every child would re-import the
    parent module (geopandas, rasterio, shap, config) before doing any work.
    This script imports only numpy/shap, so a worker's fixed cost is ~0.2 GB
    on top of its own shard (~1 GB for 100 of these 90k-node trees).

Contract
  argv: <shard.pkl> <X.npy> <out.npy> <base.npy> <batch_size> <approximate>
    shard.pkl   : RandomForestRegressor stub written by 07_shap_field.build_shards
    X.npy       : (n_pixels, n_features) float32, NaN rows already zeroed
    out.npy     : written, float64 (n_pixels, n_features) — SHAP of this shard,
                  memory-mapped and flushed per batch so a crash keeps progress
    base.npy    : written, float64 [expected_value, n_trees] of this shard
    approximate : 1 = Saabas path, 0 = exact TreeSHAP (07_shap_field.APPROXIMATE)

The parent recombines the parts with weights n_j / N (see merge_shards).
"""

import sys
import pickle
import time
from pathlib import Path

import numpy as np
import shap

# The parent's stdout is UTF-8, but a subprocess gets its own stream bound to the
# console code page;
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main(argv):
    shard_path = Path(argv[0])
    x_path     = Path(argv[1])
    out_path   = Path(argv[2])
    base_path  = Path(argv[3])
    batch_size = int(argv[4])
    approximate = bool(int(argv[5]))

    tag = shard_path.stem

    # mmap: the pages are shared by the OS across all workers, so the matrix
    # exists once in physical memory however many processes read it.
    X = np.load(x_path, mmap_mode="r")

    with open(shard_path, "rb") as f:
        shard = pickle.load(f)
    n_trees = len(shard.estimators_)

    t0 = time.time()
    explainer = shap.TreeExplainer(shard)
    base_value = float(np.ravel(explainer.expected_value)[0])
    del shard
    print(f"[{tag}] explainer ready in {time.time() - t0:.1f}s "
          f"({n_trees} trees, base {base_value:.4f} °C)", flush=True)

    n_pixels = X.shape[0]
    # Memory-mapped output, flushed after every batch: exact TreeSHAP on the
    # full forest runs for hours, and a crash must not throw that away. The file
    # is a plain .npy once complete, so the parent contract is unchanged.
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype="float64",
                                    shape=X.shape)

    t_shap = time.time()
    for start in range(0, n_pixels, batch_size):
        end = min(start + batch_size, n_pixels)
        X_b = np.array(X[start:end], dtype="float32", copy=True)
        out[start:end] = explainer.shap_values(
            X_b, approximate=approximate, check_additivity=True)
        out.flush()
        del X_b
        print(f"[{tag}] {end:>9,}/{n_pixels:,} px "
              f"({end / n_pixels * 100:5.1f}%)  {time.time() - t_shap:7.1f}s",
              flush=True)

    del out
    np.save(base_path, np.array([base_value, float(n_trees)], dtype="float64"))
    print(f"[{tag}] done in {time.time() - t0:.1f}s → {out_path.name}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
