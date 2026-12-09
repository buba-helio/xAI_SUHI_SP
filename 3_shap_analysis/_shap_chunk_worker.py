# -*- coding: utf-8 -*-
"""
_shap_chunk_worker.py — exact TreeSHAP for a list of PIXEL chunks
=================================================================
Called by 07d_shap_field_chunked.py, one process per worker. Unlike
_shap_shard_worker.py (which splits the forest and makes every worker read
every pixel), this one holds the **whole** forest and explains its own slice
of pixels. That is affordable here because the forest is capped to a few
dozen trees, and it is what makes the run resumable: SHAP for a pixel depends
only on that pixel and the forest.

The pixel matrix is memory-mapped, so all workers share one copy. Each chunk
is written atomically (tmp + replace) — an interrupted run can never leave a
half-written chunk that a later resume would trust.

    argv: <X.npy> <model.pkl> <out_dir> <chunk_pixels> <id>,<id>,...
"""

import os
import pickle
import sys
import time

import numpy as np
import shap


def main():
    x_path, model_path, out_dir, chunk_pixels = sys.argv[1:5]
    ids = [int(t) for t in sys.argv[5].split(",") if t != ""]
    chunk_pixels = int(chunk_pixels)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    explainer = shap.TreeExplainer(model)
    base_value = float(np.ravel(explainer.expected_value)[0])

    X = np.load(x_path, mmap_mode="r")
    n_pixels, n_features = X.shape
    print(f"  [w{os.getpid()}] ready: {n_pixels:,} px, {len(ids)} chunk(s), "
          f"base={base_value:.4f}", flush=True)

    for cid in ids:
        start = cid * chunk_pixels
        stop = min(start + chunk_pixels, n_pixels)
        if stop <= start:
            continue

        out = os.path.join(out_dir, f"chunk_{cid:05d}.npz")
        if os.path.exists(out):
            print(f"  [w{os.getpid()}] chunk {cid:5d} done already — skip",
                  flush=True)
            continue

        t0 = time.time()
        block = np.asarray(X[start:stop], dtype="float32")
        sv = explainer.shap_values(block, approximate=False,
                                   check_additivity=True)
        sv = np.asarray(sv, dtype="float32").reshape(stop - start, n_features)

        tmp = out + ".tmp.npz"
        np.savez(tmp, shap_vals=sv, base_value=np.float64(base_value))
        os.replace(tmp, out)

        print(f"  [w{os.getpid()}] chunk {cid:5d}  {start:>9,}-{stop:<9,} "
              f"{stop - start:>5,} px  {time.time() - t0:6.1f}s", flush=True)

        del block, sv


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
