# -*- coding: utf-8 -*-
"""
07_shap_field.py — SHAP field over the São Paulo pixels (UHI São Paulo)
======================================================================
Pixel-level SHAP for the all-predictors model of script 06. A single pass over
the municipality produces the field every downstream step reads; the urban field
(PDE 2014 urban zone) is sliced out of those same arrays. TreeExplainer is
deterministic per pixel, so the slice
is identical to a dedicated urban pass — the script asserts that row for row.

shap 0.46 explains one tree at a time on a single core, so the only way to use
the machine is to shard the forest: the N trees are split into N_SHAP_WORKERS
stubs sharing the *same* fitted trees, each explained by its own process, and
the per-shard fields are recombined with weights n_j / N. SHAP over a forest is
additive over its trees, so the merged field equals a serial pass over all N
trees; only the float summation order changes (~1e-16 before the float32 cast).

Pipeline
  1)  Load checkpoint (script 04): grid, municipality mask, feature rasters
  2)  Load the RF model (script 06), cap the number of trees explained
  3)  Build the pixel matrix once, shard the forest, explain the shards in
      parallel worker processes, merge the parts
  4)  Save shap_full_municipality_{MODEL}.npz
  5)  Slice the urban zone out of the same arrays → shap_full_urban_{MODEL}.npz
  6)  Optional GeoTIFF exports (off by default, see WRITE_RASTER_EXPORTS)

Inputs
  outputs/2_random_forest/checkpoint_step4.pkl            (script 04)
  outputs/2_random_forest/{MODEL}/rf_model.pkl            (script 06)
  outputs/2_random_forest/{MODEL}/pixel_arrays.pkl        (script 06)
  data/geoportal_pde2014_v_zu_zr_01a_map_v2.geojson       (urban zone, PDE 2014)

Outputs → outputs/3_shap_analysis/
  shap_full_municipality_{MODEL}.npz
  shap_full_urban_{MODEL}.npz

Consumed by
  shap_full_urban_{MODEL}.npz        → 07b_shap_figures, 08*, 09, 13, 14
  shap_full_municipality_{MODEL}.npz → 07b_shap_figures, 07c_shap_vif, 13

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import os
import gc
import time
import pickle
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize as _rasterize
import shap
from sklearn.ensemble import RandomForestRegressor

from config import (RASTER_FILES, OUTPUT_DIR, TARGET, LABELS_SHORT, MODEL_NAME,
                    TOPO_FEATURES, BOUNDARY_PATH, ZONING_PATH, URBAN_FIELD,
                    URBAN_VALUE)

# Windows consoles often default to a legacy code page that cannot encode the
# °C / ≈ glyphs printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

BATCH_SIZE        = 30_000    # pixels explained per batch (bounds RAM)
N_ESTIMATORS_SHAP = 300       # cap; clipped to the number of trained trees
SCOPES            = ("municipality", "urban")

# The urban field is a slice of the municipality field: same forest, same
# pixels, same explainer, so the values are identical and a second pass is pure
# waste. Set to False only if the two fields must be produced independently.
DERIVE_URBAN_FROM_MUNICIPALITY = True

# GeoTIFF exports: dominant heating driver, actionable driver and one signed
# SHAP raster per feature, for each scope. Nothing downstream reads them
# (13_dominant_driver recomputes the drivers from the npz), so they are off.
WRITE_RASTER_EXPORTS = False

# shap_values(approximate=...) — True is the Saabas path, False is exact
# TreeSHAP. 
APPROXIMATE = True

# Parallelism. The reference machine has 4 physical / 8 logical cores and ~4 GB
# free, so 3 workers is the default. The run is
# refused outright when the forest would not fit in RAM (resolve_n_workers).
N_SHAP_WORKERS   = 3
MAX_SHAP_WORKERS = 4
SHARD_STAGGER_S  = 10         # delay between worker starts, offsets peak RAM
KEEP_SHAP_TMP    = False      # keep shard/part files for a later re-merge

NODATA       = -9999.0
PX_AREA_KM2  = 900 / 1e6      # 30 m grid
RF_DIR       = OUTPUT_DIR / "2_random_forest"
SHAP_DIR     = OUTPUT_DIR / "3_shap_analysis"
SHAP_TIF_DIR = SHAP_DIR / "shap_por_variavel"
SHAP_TMP_DIR = SHAP_DIR / "_shap_tmp"
WORKER_SCRIPT = Path(__file__).resolve().with_name("_shap_shard_worker.py")

# RAM budget (GB) for the forest, the trees and the parent process. 
FOREST_SHAP_GB  = 2.2
FOREST_TREES_GB = 1.25
PARENT_PEAK_GB  = 0.25    # masks + pixel matrix (rasters are released first)
SAFETY_GB       = 0.15


# =============================================================================
#%% 2) MACHINE — RAM BUDGET
# =============================================================================

def available_ram_gb():
    """Physically available RAM in GB, or None when it cannot be measured."""
    import ctypes
    if not hasattr(ctypes, "windll"):
        return None

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPhys / 1024 ** 3


def resolve_n_workers(requested=None):
    """Clamp the worker count to the machine and refuse to start into swap."""
    if requested is None:
        requested = N_SHAP_WORKERS
    n_workers = max(1, min(int(requested), MAX_SHAP_WORKERS, os.cpu_count() or 1))
    need  = FOREST_SHAP_GB + FOREST_TREES_GB / n_workers + PARENT_PEAK_GB + SAFETY_GB
    avail = available_ram_gb()

    if avail is not None and avail < need:
        raise RuntimeError(
            f"\n  Not enough available RAM for {n_workers} SHAP workers.\n"
            f"  Need about {need:.1f} GB, available {avail:.1f} GB.\n"
            "  Close some applications or lower N_SHAP_WORKERS, then retry: "
            "this script refuses to start a run that would swap.")

    if avail is not None:
        print(f"  Workers        : {n_workers}  "
              f"(available RAM {avail:.1f} GB, need ≈ {need:.1f} GB)")
    else:
        print(f"  Workers        : {n_workers}")
    return n_workers


def print_header():
    print("\n" + "=" * 65)
    print("07 — SHAP FIELD — MUNICIPALITY OF SÃO PAULO + URBAN ZONE")
    print("=" * 65)
    print(f"\n  Model          : {MODEL_NAME}")
    print(f"  Scopes         : {', '.join(SCOPES)}")
    print(f"  Batch size     : {BATCH_SIZE:,} px")
    print(f"  Trees (SHAP)   : {N_ESTIMATORS_SHAP}")
    print(f"  SHAP mode      : "
          f"{'approximate (Saabas)' if APPROXIMATE else 'exact TreeSHAP'}")
    print(f"  Raster exports : {WRITE_RASTER_EXPORTS}")
    print(f"  Output         : {SHAP_DIR}")


# =============================================================================
#%% 3) CHECKPOINT — GRID, MUNICIPALITY MASK, FEATURE RASTERS
# =============================================================================

def load_checkpoint():
    """Grid, municipality mask and feature rasters from script 04."""
    print("\nLoading checkpoint from script 04 ...")

    checkpoint_path = RF_DIR / "checkpoint_step4.pkl"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"\n  Checkpoint not found: {checkpoint_path}\n"
            "  Run 04_CVblocks_TrainTestSplit.py first."
        )

    with open(checkpoint_path, "rb") as f:
        ck = pickle.load(f)

    print(f"  Grid : {ck['height']} × {ck['width']} px")
    print(f"  CRS  : {ck['ref_crs']}")
    return ck


# =============================================================================
#%% 4) MASKS — MUNICIPALITY AND URBAN ZONE (PDE 2014)
# =============================================================================

def build_urban_mask(sp_mask, ref_crs, ref_transform, height, width):
    """PDE 2014 urban zone rasterized on the model grid, inside the municipality."""
    if not ZONING_PATH.exists():
        raise FileNotFoundError(f"Zoning file not found: {ZONING_PATH}")

    zoning = gpd.read_file(ZONING_PATH)
    if zoning.crs != ref_crs:
        zoning = zoning.to_crs(ref_crs)
    zones = zoning[zoning[URBAN_FIELD] == URBAN_VALUE]
    if zones.empty:
        raise RuntimeError(f"No '{URBAN_VALUE}' features in {ZONING_PATH.name} "
                           f"— check {URBAN_FIELD}.")

    mask = _rasterize(
        [(geom, 1) for geom in zones.geometry],
        out_shape=(height, width), transform=ref_transform,
        fill=0, dtype="uint8", all_touched=False,
    ).astype(bool)
    del zoning, zones
    gc.collect()
    return mask & sp_mask


def build_masks(sp_mask, grid):
    """Municipality mask from the checkpoint plus the PDE 2014 urban zone."""
    print("\nBuilding masks ...")

    ref_crs       = grid["crs"]
    ref_transform = grid["transform"]
    height, width = grid["height"], grid["width"]

    # sp_mask already is the municipality rasterized by script 04; redoing it from
    # the shapefile only guards against a stale checkpoint.
    if BOUNDARY_PATH.exists():
        boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
        if boundary.crs != ref_crs:
            boundary = boundary.to_crs(ref_crs)
        bnd_mask = _rasterize(
            [(geom, 1) for geom in boundary.geometry],
            out_shape=(height, width), transform=ref_transform,
            fill=0, dtype="uint8", all_touched=False,
        ).astype(bool)
        del boundary
        gc.collect()
        if bnd_mask.sum() and abs(int(bnd_mask.sum()) - int(sp_mask.sum())) / sp_mask.sum() > 0.01:
            print(f"  Warning: boundary raster has {int(bnd_mask.sum()):,} px vs "
                  f"checkpoint sp_mask {int(sp_mask.sum()):,} — using the checkpoint.")
        del bnd_mask
        gc.collect()

    urban_mask = build_urban_mask(sp_mask, ref_crs, ref_transform, height, width)
    masks = {"municipality": sp_mask, "urban": urban_mask}

    n_mun = int(sp_mask.sum())
    n_urb = int(urban_mask.sum())
    print(f"  municipality : {n_mun:>10,} px  ({n_mun * PX_AREA_KM2:,.0f} km²)")
    print(f"  urban (PDE)  : {n_urb:>10,} px  ({n_urb * PX_AREA_KM2:,.0f} km²)")
    print(f"  non-urban    : {n_mun - n_urb:>10,} px  "
          f"({(n_mun - n_urb) * PX_AREA_KM2:,.0f} km²)")

    for scope in SCOPES:
        if int(masks[scope].sum()) == 0:
            raise RuntimeError(f"No pixels in scope '{scope}' — check CRS and masks.")

    return masks


# =============================================================================
#%% 5) MODEL — LOAD, CAP THE TREES EXPLAINED, READ THE FEATURE ORDER
# =============================================================================

def read_feature_names():
    """Feature order the model was trained on (script 06)."""
    with open(RF_DIR / MODEL_NAME / "pixel_arrays.pkl", "rb") as f:
        return list(pickle.load(f)["feature_names"])


def load_model():
    """RF model of script 06, capped to the trees SHAP will explain."""
    model_path = RF_DIR / MODEL_NAME / "rf_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"\n  Model not found: {model_path}\n"
            "  Run 06_rf_final_model.py first."
        )

    print(f"  Loading {model_path.name} ...")
    with open(model_path, "rb") as f:
        rf_model = pickle.load(f)

    # SHAP must describe the forest that is actually scored; the object is a
    # throwaway loaded from disk, so truncating it only affects this script.
    n_shap = min(N_ESTIMATORS_SHAP, len(rf_model.estimators_))
    if n_shap < len(rf_model.estimators_):
        rf_model.estimators_ = rf_model.estimators_[:n_shap]
        rf_model.n_estimators = n_shap

    return rf_model


# =============================================================================
#%% 6) PIXEL MATRIX — BUILT ONCE, SHARED BY ALL WORKERS
# =============================================================================

def build_matrix(rows, cols, feature_names, rasters):
    """(n_pixels, n_features) float32 in pixel order + the NaN-row mask.
    """
    n_pixels, n_features = len(rows), len(feature_names)
    X = np.empty((n_pixels, n_features), dtype="float32")
    for fi, feat in enumerate(feature_names):
        arr = rasters[feat]
        X[:, fi] = (arr if arr.dtype == np.float32 else arr.astype("float32"))[rows, cols]

    nan_mask = ~np.isfinite(X).all(axis=1)
    X[nan_mask] = 0.0
    return X, nan_mask


# =============================================================================
#%% 7) FOREST SHARDS AND WORKER PROCESSES
# =============================================================================

def build_shards(rf_model, work_dir, n_workers):
    """Split the fitted forest into `n_workers` RandomForestRegressor stubs.
    """
    trees   = list(rf_model.estimators_)
    n_total = len(trees)
    bounds  = np.linspace(0, n_total, n_workers + 1).round().astype(int)

    shards = []
    for j in range(n_workers):
        lo, hi = int(bounds[j]), int(bounds[j + 1])
        sub = RandomForestRegressor(n_estimators=hi - lo,
                                    random_state=rf_model.random_state)
        sub.estimators_    = trees[lo:hi]
        sub.n_outputs_     = rf_model.n_outputs_
        sub.criterion      = rf_model.criterion
        if hasattr(rf_model, "n_features_in_"):
            sub.n_features_in_ = rf_model.n_features_in_
        if hasattr(rf_model, "estimators_features_"):
            sub.estimators_features_ = rf_model.estimators_features_[lo:hi]

        path = work_dir / f"shard_{j:02d}.pkl"
        with open(path, "wb") as f:
            pickle.dump(sub, f, protocol=5)
        shards.append((path, hi - lo))
        del sub

    gc.collect()
    print(f"  Sharded {n_total} trees → {n_workers} workers "
          f"{[n for _, n in shards]}  "
          f"({sum(p.stat().st_size for p, _ in shards) / 1024**2:.0f} MB)")
    return shards


def run_shard_workers(shards, x_path, work_dir, batch_size=None,
                      stagger_s=SHARD_STAGGER_S, approximate=None):
    """Start one subprocess per shard, staggered, and wait for all of them.

    `approximate` and `batch_size` are resolved here, not in the signature: a
    default of APPROXIMATE/BATCH_SIZE would be bound at import time, so a caller
    that flips the module constants (the exact-SHAP sample driver does, to get a
    smaller batch and durable progress) would silently keep the module values.
    """
    if approximate is None:
        approximate = APPROXIMATE
    if batch_size is None:
        batch_size = BATCH_SIZE
    procs, parts = [], []
    for j, (shard_path, n_trees) in enumerate(shards):
        out_path  = work_dir / f"shap_part_{j:02d}.npy"
        base_path = work_dir / f"shap_part_{j:02d}.base.npy"
        if j:
            # Do not let two workers build their explainer at the same instant:
            # that is the memory peak, and the runs are minutes long anyway.
            time.sleep(stagger_s)
        procs.append(subprocess.Popen(
            [sys.executable, str(WORKER_SCRIPT),
             str(shard_path), str(x_path), str(out_path), str(base_path),
             str(batch_size), str(int(approximate))]))
        parts.append((out_path, base_path, n_trees))
        print(f"  worker {j + 1}/{len(shards)} started "
              f"(pid {procs[-1].pid}, {n_trees} trees)")

    codes = [p.wait() for p in procs]
    failed = [j for j, code in enumerate(codes) if code != 0]
    if failed:
        raise RuntimeError(
            f"SHAP worker(s) {failed} failed with exit code "
            f"{[codes[j] for j in failed]} — see the output above.")
    return parts


def merge_shards(parts, n_total, nan_mask):
    """Weighted average of the shard fields back into the full-forest field.
    shap scales every tree by 1/len(estimators_) before summing, so a shard of
    n_j trees already carries 1/n_j. Its share of the full field is therefore
    n_j / N — getting that weight wrong rescales every value, hence the explicit
    normalisation by n_total.
    """
    shap_vals  = None
    base_value = 0.0

    for out_path, base_path, n_j in parts:
        weight = n_j / n_total
        part   = np.load(out_path, mmap_mode="r")
        if shap_vals is None:
            shap_vals = np.zeros(part.shape, dtype="float64")
        shap_vals += weight * part
        del part

        base_j, trees_j = np.load(base_path)
        if int(trees_j) != n_j:
            raise RuntimeError(f"{out_path.name}: shard has {int(trees_j)} trees, "
                               f"expected {n_j}.")
        base_value += weight * float(base_j)

    shap_vals = shap_vals.astype("float32")
    shap_vals[nan_mask] = np.nan
    return shap_vals, float(base_value)


# =============================================================================
#%% 8) SHAP FIELD FOR ONE SCOPE
# =============================================================================

def print_scope_banner(scope, n_pixels):
    print(f"\n{'=' * 65}")
    print(f"  SCOPE: {scope}  ({n_pixels:,} pixels)")
    print(f"{'=' * 65}")


def read_lst_values(rows, cols):
    print("\n  Loading LST raster ...")
    with rasterio.open(RASTER_FILES[TARGET]) as src:
        lst_full = src.read(1).astype("float32")
    return lst_full[rows, cols]


def finalize_field(scope, rows, cols, shap_vals, base_value, feature_names,
                   t0, pixels_with_nan=0):
    """Attach LST, null the invalid rows and package the field dict."""
    lst_vals = read_lst_values(rows, cols)

    valid = np.isfinite(shap_vals).all(axis=1)
    lst_vals[~valid] = np.nan
    n_valid  = int(valid.sum())
    n_pixels = len(rows)

    if pixels_with_nan:
        print(f"\n  Warning: {pixels_with_nan:,} pixels with NaN (water/nodata)")

    print(f"\n  SHAP done in {(time.time() - t0) / 60:.1f} min")
    print(f"  shap_vals  : {shap_vals.shape} [{shap_vals.dtype}]")
    print(f"  With SHAP  : {n_valid:,} / {n_pixels:,} "
          f"({n_valid / n_pixels * 100:.2f}%)")

    return {"shap_vals": shap_vals, "rows": rows, "cols": cols,
            "lst": lst_vals, "base_value": base_value,
            "feature_names": feature_names,
            "_time_min": (time.time() - t0) / 60}


def compute_field_serial(scope, rows, cols, X, nan_mask, feature_names):
    """SHAP for every pixel in `mask` with one explainer over the whole forest."""
    n_pixels   = len(rows)
    n_features = len(feature_names)
    print_scope_banner(scope, n_pixels)

    rf_model = load_model()

    t0 = time.time()
    explainer  = shap.TreeExplainer(rf_model)
    base_value = float(np.ravel(explainer.expected_value)[0])
    del rf_model
    gc.collect()
    print(f"  Base value : {base_value:.4f} °C")
    print(f"  Features   : {n_features} → {feature_names}")

    n_batches       = int(np.ceil(n_pixels / BATCH_SIZE))
    shap_vals       = np.zeros((n_pixels, n_features), dtype="float32")
    times_per_batch = []

    for i in range(n_batches):
        t_batch = time.time()
        start   = i * BATCH_SIZE
        end     = min(start + BATCH_SIZE, n_pixels)

        sv = explainer.shap_values(X[start:end], approximate=APPROXIMATE,
                                   check_additivity=True)
        shap_vals[start:end] = sv.astype("float32")
        del sv
        gc.collect()

        elapsed = time.time() - t_batch
        times_per_batch.append(elapsed)
        remaining = (n_batches - i - 1) * float(np.mean(times_per_batch))
        print(f"  Batch {i + 1:4d}/{n_batches}  ({(i + 1) / n_batches * 100:5.1f}%)  "
              f"{elapsed:5.1f}s/batch  remaining ≈ {remaining / 60:.1f} min")

    del explainer, X
    gc.collect()
    shap_vals[nan_mask] = np.nan      # never fabricate SHAP for water

    return finalize_field(scope, rows, cols, shap_vals, base_value,
                          feature_names, t0, int(nan_mask.sum()))


def compute_field_parallel(scope, rows, cols, X, nan_mask, feature_names, n_workers):
    """SHAP for every pixel in `mask`, forest sharded over `n_workers` processes."""
    n_pixels   = len(rows)
    n_features = len(feature_names)
    print_scope_banner(scope, n_pixels)

    print(f"  Features   : {n_features} → {feature_names}")

    t0 = time.time()
    work_dir = SHAP_TMP_DIR / scope
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    # mmap by the workers: the matrix exists once in physical memory however many
    # processes read it, and no rasters cross a process boundary.
    x_path = work_dir / "X.npy"
    np.save(x_path, X)
    print(f"  Matrix     : {x_path.name}  "
          f"({x_path.stat().st_size / 1024**2:.0f} MB, shared by all workers)")

    rf_model = load_model()
    shards  = build_shards(rf_model, work_dir, n_workers)
    n_trees = sum(n for _, n in shards)
    del rf_model
    gc.collect()

    parts = run_shard_workers(shards, x_path, work_dir)

    print(f"\n  Merging {len(parts)} shard fields ...")
    shap_vals, base_value = merge_shards(parts, n_trees, nan_mask)
    print(f"  Base value : {base_value:.4f} °C")

    field = finalize_field(scope, rows, cols, shap_vals, base_value,
                           feature_names, t0, int(nan_mask.sum()))

    if not KEEP_SHAP_TMP:
        shutil.rmtree(work_dir, ignore_errors=True)
    return field


def compute_field(scope, rows, cols, X, nan_mask, feature_names, n_workers):
    if n_workers > 1:
        return compute_field_parallel(scope, rows, cols, X, nan_mask,
                                      feature_names, n_workers)
    return compute_field_serial(scope, rows, cols, X, nan_mask, feature_names)


def derive_urban(municipality_field, urban_mask):
    """Slice the urban pixels out of the municipality field, order preserved.
    """
    keep = urban_mask[municipality_field["rows"], municipality_field["cols"]]
    urban = {}
    for key, value in municipality_field.items():
        urban[key] = value[keep] if isinstance(value, np.ndarray) else value

    exp_rows, exp_cols = np.where(urban_mask)
    same = (np.array_equal(urban["rows"], exp_rows)
            and np.array_equal(urban["cols"], exp_cols))
    print(f"\n  pixels        : {len(urban['rows']):,}")
    print(f"  rows/cols equal np.where(urban mask): {same}")
    if not same:
        raise RuntimeError(
            "Urban slice does not match the urban mask — check the row order of "
            "the municipality mask."
        )
    return urban


# =============================================================================
#%% 9) SAVE + OPTIONAL RASTER EXPORTS
# =============================================================================

def save_field(scope, field, feature_names):
    """The npz contract every downstream script reads: six keys, same names."""
    out = SHAP_DIR / f"shap_full_{scope}_{MODEL_NAME}.npz"
    print(f"\nSaving {out.name} ...")
    np.savez_compressed(
        out,
        shap_vals     = field["shap_vals"],
        rows          = field["rows"],
        cols          = field["cols"],
        lst           = field["lst"],
        feature_names = np.array(feature_names),
        base_value    = field["base_value"],
    )
    print(f"  {out.name}  ({out.stat().st_size / (1024 * 1024):.1f} MB)")
    return out


def _write_raster(path, values, rows, cols, description, grid):
    raster = np.full((grid["height"], grid["width"]), NODATA, dtype="float32")
    raster[rows, cols] = values
    meta = {"driver": "GTiff", "height": grid["height"], "width": grid["width"],
            "count": 1, "dtype": "float32", "nodata": NODATA,
            "crs": grid["crs"], "transform": grid["transform"],
            "compress": "deflate", "predictor": 3}
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(raster, 1)
        dst.set_band_description(1, description)
    del raster


def export_rasters(scope, field, feature_names, grid):
    """Dominant driver, actionable driver and signed SHAP per feature."""
    SHAP_TIF_DIR.mkdir(parents=True, exist_ok=True)
    shap_vals  = field["shap_vals"]
    rows, cols = field["rows"], field["cols"]
    valid      = np.isfinite(shap_vals).all(axis=1)

    print(f"\nExporting rasters ({scope}) ...")

    driver = np.argmax(shap_vals[valid], axis=1)
    _write_raster(SHAP_TIF_DIR / f"uhi_driver_dominant_{scope}_{MODEL_NAME}.tif",
                  (driver + 1).astype("float32"), rows[valid], cols[valid],
                  f"Dominant heating driver ({scope})", grid)
    print("  dominant driver:")
    for fi, fname in enumerate(feature_names):
        n_px = int((driver == fi).sum())
        print(f"    {fi + 1:2d} = {LABELS_SHORT.get(fname, fname):<22s}"
              f"({n_px:>9,} px  {n_px / max(len(driver), 1) * 100:>5.1f}%)")

    act_idx = np.array([fi for fi, fn in enumerate(feature_names)
                        if fn not in TOPO_FEATURES], dtype="int32")
    act_driver = act_idx[np.argmax(shap_vals[valid][:, act_idx], axis=1)]
    _write_raster(SHAP_TIF_DIR / f"uhi_driver_actionable_{scope}_{MODEL_NAME}.tif",
                  (act_driver + 1).astype("float32"), rows[valid], cols[valid],
                  f"Actionable heating driver, topography excluded ({scope})", grid)
    print("  actionable driver:")
    for fi in act_idx:
        fname = feature_names[fi]
        n_px = int((act_driver == fi).sum())
        print(f"    {fi + 1:2d} = {LABELS_SHORT.get(fname, fname):<22s}"
              f"({n_px:>9,} px  {n_px / max(len(act_driver), 1) * 100:>5.1f}%)")

    for fi, fname in enumerate(feature_names):
        _write_raster(SHAP_TIF_DIR / f"shap_{fname}_{scope}_{MODEL_NAME}.tif",
                      shap_vals[valid, fi], rows[valid], cols[valid],
                      f"SHAP (°C) — {fname} ({scope})", grid)
    print(f"  signed SHAP : {len(feature_names)} rasters → {SHAP_TIF_DIR.name}/")


# =============================================================================
#%% 10) MAIN — MUNICIPALITY PASS, THEN THE URBAN SLICE
# =============================================================================

def print_summary(fields, time_used):
    print("\n" + "=" * 65)
    print("SUMMARY — 07_shap_field.py")
    print("=" * 65)
    for scope in SCOPES:
        field = fields[scope]
        n     = len(field["rows"])
        n_ok  = int(np.isfinite(field["shap_vals"]).all(axis=1).sum())
        print(f"\n  [{scope}]")
        print(f"    pixels      : {n:,}")
        print(f"    with SHAP   : {n_ok:,}  ({n_ok / n * 100:.2f}%)")
        print(f"    base value  : {field['base_value']:.4f} °C")
        if time_used[scope]:
            print(f"    SHAP time   : {time_used[scope]:.1f} min")
        else:
            print(f"    SHAP time   : 0.0 min (sliced from municipality)")
        print(f"    file        : shap_full_{scope}_{MODEL_NAME}.npz")
    print(f"\n  Exported to : {SHAP_DIR}")
    print("  Read by     : 07b_shap_figures, 08*, 09, 13, 14 (urban)")
    print("                07b_shap_figures, 07c_shap_vif, 13 (municipality)")
    print("  Next step   : 07b_shap_figures.py (figures and summary tables)")
    print("=" * 65 + "\n")


def main():
    print_header()
    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    if not WORKER_SCRIPT.exists():
        raise FileNotFoundError(f"Worker script not found: {WORKER_SCRIPT}")

    n_workers = resolve_n_workers()

    ck = load_checkpoint()
    rasters = ck.pop("rasters")
    sp_mask = ck["sp_mask"]
    grid = {"height": ck["height"], "width": ck["width"],
            "crs": ck["ref_crs"], "transform": ck["ref_transform"]}
    del ck
    gc.collect()

    masks = build_masks(sp_mask, grid)
    feature_names = read_feature_names()

    fields, time_used = {}, {}
    for scope in SCOPES:
        derive = (scope == "urban" and DERIVE_URBAN_FROM_MUNICIPALITY
                  and "municipality" in fields)
        if derive:
            print("\n" + "=" * 65)
            print("  SCOPE: urban — sliced from the municipality field")
            print("=" * 65)
            fields[scope]    = derive_urban(fields["municipality"], masks["urban"])
            time_used[scope] = 0.0
        else:
            rows, cols = np.where(masks[scope])
            print("\n  Building pixel matrix ...")
            X, nan_mask = build_matrix(rows, cols, feature_names, rasters)
            if (scope == SCOPES[0] and DERIVE_URBAN_FROM_MUNICIPALITY
                    and "urban" in SCOPES):
                rasters = None
                gc.collect()
            fields[scope]    = compute_field(scope, rows, cols, X, nan_mask,
                                             feature_names, n_workers)
            del X
            gc.collect()
            time_used[scope] = fields[scope]["_time_min"]

    feature_names = fields[SCOPES[0]]["feature_names"]
    for scope in SCOPES:
        save_field(scope, fields[scope], feature_names)
        if WRITE_RASTER_EXPORTS:
            export_rasters(scope, fields[scope], feature_names, grid)

    print_summary(fields, time_used)


if __name__ == "__main__":
    main()
