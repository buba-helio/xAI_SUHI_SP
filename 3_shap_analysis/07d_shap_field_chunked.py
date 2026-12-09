# -*- coding: utf-8 -*-
"""
07d_shap_field_chunked.py — exact TreeSHAP over the municipality, resumable
==========================================================================
Why this exists: 07_shap_field.py shards by TREE and writes the single output
npz only after every worker finishes. An interrupted run therefore loses
everything — and this machine reboots nightly (Windows Automatic Maintenance),
which makes a multi-day job impossible under that design.

This script shards by PIXEL instead:

  * the pixel matrix is memory-mapped once and shared by all workers;
  * each worker holds the whole (capped) forest and explains its own chunks;
  * every chunk is written atomically, and an existing chunk is skipped.

Ctrl-C, a crash or a reboot costs at most one chunk. SHAP is per-pixel
independent, so the merge is a plain concatenation in index order: the result
is identical to one uninterrupted run.

The output keeps the same six-key contract every downstream script reads
(shap_vals, rows, cols, lst, feature_names, base_value) — see save_field()
in 07_shap_field.py. Only the model scope and the schedule change.

    python 3_shap_analysis/07d_shap_field_chunked.py
    python 3_shap_analysis/07d_shap_field_chunked.py --merge-only

Left untouched on purpose: 07_shap_field.py, so the published pipeline stays
reproducible exactly as it was.
"""

import gc
import importlib.util
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load 07_shap_field.py as a module so the mask/matrix/finalize/save helpers
# are reused verbatim rather than copied (a copy would drift).
_spec = importlib.util.spec_from_file_location(
    "shap_field_base", Path(__file__).with_name("07_shap_field.py"))
sf = importlib.util.module_from_spec(_spec)
sys.modules["shap_field_base"] = sf
_spec.loader.exec_module(sf)

# ---------------------------------------------------------------------------
ARGV = sys.argv[1:]
TEST_MODE = "--test" in ARGV          # smoke test: tiny pixel count, own dir

SCOPE              = "municipality"   # whole municipality, not the urban zone
N_ESTIMATORS_CHUNK = 50               # trees explained (same cut the app ships)
CHUNK_PIXELS       = 50 if TEST_MODE else 4000   # ≈1 h/chunk at production size
N_WORKERS          = 2 if TEST_MODE else 6       # ~0.6 GB each (model+explainer)
STAGGER_S          = 5                # offsets the explainer-build RAM peak
POLL_S             = 20
TEST_PIXELS        = 250              # only used by --test

WORKER    = Path(__file__).with_name("_shap_chunk_worker.py")
WORK_DIR  = (sf.SHAP_DIR / ("_shap_chunks_test" if TEST_MODE else "_shap_chunks")
             / SCOPE)
_SUFFIX   = "_TEST" if TEST_MODE else ""
OUT_NPZ   = sf.SHAP_DIR / f"shap_full_{SCOPE}_{sf.MODEL_NAME}{_SUFFIX}.npz"
META_NPZ  = WORK_DIR / "meta.npz"
X_NPY     = WORK_DIR / "X.npy"
MODEL_PKL = WORK_DIR / f"model_{N_ESTIMATORS_CHUNK}.pkl"

# Keep the reused module's banner truthful about what actually runs.
sf.N_ESTIMATORS_SHAP = N_ESTIMATORS_CHUNK
sf.APPROXIMATE = False
sf.SCOPES = (SCOPE,)


def _mb(path):
    return path.stat().st_size / 1024 ** 2


def chunk_path(cid):
    return WORK_DIR / f"chunk_{cid:05d}.npz"


def n_chunks(n_pixels):
    return int(math.ceil(n_pixels / CHUNK_PIXELS))


# =============================================================================
# PREPARE — masks, pixel order, shared matrix (cached, so a resume is instant)
# =============================================================================
def prepare(limit=None):
    """Build (once) or reload the pixel matrix, ordering and NaN mask.

    `limit` exists only for --test: it truncates the pixel list after the mask
    so the whole pipeline can be exercised in minutes.
    """
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    if META_NPZ.exists() and X_NPY.exists():
        meta = np.load(META_NPZ)
        rows, cols = meta["rows"], meta["cols"]
        nan_mask = meta["nan_mask"]
        feature_names = [str(f) for f in meta["feature_names"]]
        print(f"  Reusing cached plan: {len(rows):,} px, "
              f"{_mb(X_NPY):.0f} MB matrix")
        return rows, cols, nan_mask, feature_names

    ck = sf.load_checkpoint()
    rasters = ck.pop("rasters")
    sp_mask = ck["sp_mask"]
    grid = {"height": ck["height"], "width": ck["width"],
            "crs": ck["ref_crs"], "transform": ck["ref_transform"]}
    del ck
    gc.collect()

    masks = sf.build_masks(sp_mask, grid)
    feature_names = sf.read_feature_names()

    rows, cols = np.where(masks[SCOPE])
    if len(rows) == 0:
        raise SystemExit(f"no pixels in scope '{SCOPE}'")
    print(f"\n  Scope {SCOPE}: {len(rows):,} px")
    if limit is not None:
        rows, cols = rows[:limit], cols[:limit]
        print(f"  TEST MODE: truncated to the first {len(rows):,} px")

    print("  Building pixel matrix ...")
    X, nan_mask = sf.build_matrix(rows, cols, feature_names, rasters)
    del rasters, masks
    gc.collect()

    np.save(X_NPY, X)
    print(f"  Matrix cached: {X_NPY.name} ({_mb(X_NPY):.0f} MB, shared by workers)")
    del X
    gc.collect()

    np.savez(META_NPZ,
             rows=rows.astype("int64"), cols=cols.astype("int64"),
             nan_mask=nan_mask, feature_names=np.array(feature_names))
    return rows, cols, nan_mask, feature_names


def ensure_model():
    """Cap the forest once and cache it, so workers never load the 1.9 GB file."""
    if MODEL_PKL.exists():
        print(f"  Model cached: {MODEL_PKL.name} ({_mb(MODEL_PKL):.0f} MB)")
        return
    sf.N_ESTIMATORS_SHAP = N_ESTIMATORS_CHUNK
    model = sf.load_model()
    print(f"  Capping to {len(model.estimators_)} trees ...")
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Model cached: {MODEL_PKL.name} ({_mb(MODEL_PKL):.0f} MB)")
    del model
    gc.collect()


# =============================================================================
# RUN — worker processes over interleaved chunk lists
# =============================================================================
def run_workers(n_pixels):
    total = n_chunks(n_pixels)
    pending = [c for c in range(total) if not chunk_path(c).exists()]
    done = total - len(pending)
    print(f"\n  Chunks: {total} of {CHUNK_PIXELS:,} px "
          f"({done} already done, {len(pending)} to go)")
    if not pending:
        return

    n_workers = max(1, min(N_WORKERS, os.cpu_count() or 1, len(pending)))
    avail = sf.available_ram_gb()
    per_worker_gb, parent_gb = 0.75, 0.5
    if avail is not None:
        fit = int((avail - parent_gb) // per_worker_gb)
        if fit < 1:
            raise SystemExit(
                f"\n  Only {avail:.1f} GB free — not enough for even one worker "
                f"(needs ≈{per_worker_gb + parent_gb:.1f} GB). Close some apps.")
        if fit < n_workers:
            print(f"  Reducing workers {n_workers} → {fit} "
                  f"(only {avail:.1f} GB free; each worker ≈{per_worker_gb} GB)")
            n_workers = fit

    # Interleave so a slow chunk cannot leave one worker idle at the end.
    groups = [pending[i::n_workers] for i in range(n_workers)]
    groups = [g for g in groups if g]
    print(f"  Workers: {n_workers}"
          + (f"  (available RAM {avail:.1f} GB)" if avail else ""))

    procs = []
    for j, g in enumerate(groups):
        if j:
            time.sleep(STAGGER_S)
        procs.append(subprocess.Popen(
            [sys.executable, str(WORKER), str(X_NPY), str(MODEL_PKL),
             str(WORK_DIR), str(CHUNK_PIXELS),
             ",".join(str(c) for c in g)]))
        print(f"  worker {j + 1}/{len(groups)} started "
              f"(pid {procs[-1].pid}, {len(g)} chunks)")

    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(POLL_S)
        finished = sum(1 for c in range(total) if chunk_path(c).exists())
        elapsed = time.time() - t0
        if finished > done and elapsed > 0:
            rate = (finished - done) / elapsed
            eta_h = (total - finished) / rate / 3600 if rate > 0 else float("inf")
            print(f"  progress {finished}/{total}  "
                  f"({(finished - done) / elapsed * 3600:.1f} chunks/h, "
                  f"ETA ≈ {eta_h:.1f} h)", flush=True)

    failed = [j for j, p in enumerate(procs) if p.returncode != 0]
    if failed:
        raise SystemExit(
            f"\n  Worker(s) {failed} failed with exit codes "
            f"{[procs[j].returncode for j in failed]}.\n"
            "  Completed chunks are kept — re-run this script to continue.")


# =============================================================================
# MERGE — concatenate in index order, assert, back up, save
# =============================================================================
def merge():
    meta = np.load(META_NPZ)
    rows, cols = meta["rows"], meta["cols"]
    nan_mask = meta["nan_mask"]
    feature_names = [str(f) for f in meta["feature_names"]]

    n_pixels, n_feat = len(rows), len(feature_names)
    total = n_chunks(n_pixels)
    missing = [c for c in range(total) if not chunk_path(c).exists()]
    if missing:
        raise SystemExit(
            f"\n  {len(missing)} chunk(s) still missing, first: {missing[:5]}.\n"
            "  Re-run without --merge-only to finish them.")

    print(f"\n  Merging {total} chunks ({n_pixels:,} px × {n_feat} features) ...")
    shap_vals = np.zeros((n_pixels, n_feat), dtype="float32")
    bases = set()

    for cid in range(total):
        start = cid * CHUNK_PIXELS
        stop = min(start + CHUNK_PIXELS, n_pixels)
        with np.load(chunk_path(cid)) as d:
            block = d["shap_vals"]
            if block.shape != (stop - start, n_feat):
                raise SystemExit(
                    f"chunk {cid}: shape {block.shape} != "
                    f"{(stop - start, n_feat)}")
            shap_vals[start:stop] = block
            bases.add(round(float(d["base_value"]), 6))

    if len(bases) != 1:
        raise SystemExit(f"inconsistent base values across chunks: {sorted(bases)}")
    base_value = bases.pop()

    # Never fabricate SHAP where the features are absent (water / nodata).
    shap_vals[nan_mask] = np.nan
    print(f"  base={base_value:.4f} °C | "
          f"{int((~nan_mask).sum()):,} px with SHAP of {n_pixels:,}")

    if OUT_NPZ.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = OUT_NPZ.with_name(f"{OUT_NPZ.stem}.bak-{stamp}.npz")
        shutil.copy2(OUT_NPZ, backup)
        print(f"  Existing output backed up → {backup.name}")

    field = sf.finalize_field(SCOPE, rows, cols, shap_vals, base_value,
                              feature_names, time.time(), int(nan_mask.sum()))

    # Written here rather than via sf.save_field(): that helper derives its own
    # path, which ignored OUT_NPZ and (during a --test run) overwrote the real
    # municipality field. Same six keys, same dtypes.
    if TEST_MODE and not OUT_NPZ.name.endswith("_TEST.npz"):
        raise SystemExit("refusing to let test mode write a production output")
    np.savez_compressed(
        OUT_NPZ,
        shap_vals=field["shap_vals"],
        rows=field["rows"],
        cols=field["cols"],
        lst=field["lst"],
        feature_names=np.array(feature_names),
        base_value=np.float64(field["base_value"]),
    )
    print(f"  saved {OUT_NPZ.name}  ({_mb(OUT_NPZ):.1f} MB)")

    print("\n  Verify with:")
    print(f"    python -c \"import numpy as np; "
          f"d=np.load(r'{OUT_NPZ}'); "
          f"print({{k: d[k].shape for k in d.files}})\"")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    sf.print_header()
    print(f"  Mode           : chunked, resumable")
    print(f"  Scope          : {SCOPE}")
    print(f"  Trees (SHAP)   : {N_ESTIMATORS_CHUNK}")
    print(f"  Approximate    : False (exact TreeSHAP)")
    print(f"  Chunk size     : {CHUNK_PIXELS:,} px")
    print(f"  Work dir       : {WORK_DIR}")
    print(f"  Output         : {OUT_NPZ.name}")

    merge_only = "--merge-only" in ARGV
    if merge_only:
        if not (META_NPZ.exists() and X_NPY.exists()):
            raise SystemExit(
                "--merge-only needs an existing work dir; run normally first.")
    else:
        if not WORKER.exists():
            raise SystemExit(f"worker script not found: {WORKER}")
        rows, _, _, _ = prepare(limit=TEST_PIXELS if TEST_MODE else None)
        ensure_model()
        run_workers(len(rows))

    merge()


if __name__ == "__main__":
    main()
