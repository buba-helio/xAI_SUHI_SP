# -*- coding: utf-8 -*-
"""
01_preflight_check.py — UHI São Paulo
==========================================
Run this script whenever:
  - setting up the project on a new machine
  - adding or replacing a raster file
  - changing paths in config.py

Output: console only — no files written.
EDA visualization (thumbnail + boxplot) → 02_boxplots.py

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
from pathlib import Path

# ── Allow imports from project root ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
import geopandas as gpd
from config import (
    RASTER_FILES, RASTER_DIR, TARGET, BOUNDARY_PATH, OUTPUT_DIR,
    RESAMPLING_METHODS, SECTORS_PATH, SECTORS_GPKG,
)

# Windows consoles often default to a legacy code page that cannot encode the
# ✓/✗/⚠/→ glyphs printed below — force UTF-8 and degrade instead of raising
# UnicodeEncodeError.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#%% 1) Load reference grid from LST raster

print("\n" + "="*65)
print("PRE-FLIGHT CHECK — UHI São Paulo")
print("="*65)

lst_path = RASTER_FILES[TARGET]
print(f"\nReference raster (LST): {lst_path.name}")

if not lst_path.exists():
    print("  ✗ LST file not found — aborting.")
    sys.exit(1)

with rasterio.open(lst_path) as ref:
    ref_crs       = ref.crs
    ref_transform = ref.transform
    ref_shape     = (ref.height, ref.width)
    ref_res       = (ref.res[0], ref.res[1])
    ref_nodata    = ref.nodata

print(f"  CRS        : {ref_crs}")
print(f"  Shape      : {ref_shape[0]} rows × {ref_shape[1]} cols "
      f"({ref_shape[0] * ref_shape[1]:,} px)")
print(f"  Resolution : {ref_res[0]:.2f} × {ref_res[1]:.2f} m")
print(f"  NoData     : {ref_nodata}")

#%% 1b) Discover all .tif files in the active raster folder (incl. not in config)

print("\n" + "-"*90)
print(f"RASTER FOLDER SCAN — {RASTER_DIR.name}")
print("-"*90)

all_tifs = sorted(RASTER_DIR.glob("*.tif"))
configured_paths = set(str(p.resolve()) for p in RASTER_FILES.values())
unconfigured = []

for tif in all_tifs:
    resolved = str(tif.resolve())
    if resolved in configured_paths:
        print(f"  ✓ {tif.name}")
    else:
        print(f"  ⚠ NOT CONFIGURED: {tif.name}")
        unconfigured.append(tif.name)

if unconfigured:
    print(f"\n  → {len(unconfigured)} raster(s) found in {RASTER_DIR.name}/ folder "
          f"that are not in config.RASTER_FILES.")
    print("    If you want to use them, add entries to config.py.")
else:
    print(f"\n  → All {len(all_tifs)} raster(s) in {RASTER_DIR.name}/ folder "
          f"are configured in RASTER_FILES.")

#%% 2) Check all rasters + basic statistics

print("\n" + "-"*90)
print(f"  {'Feature':<22} {'Status':<18} {'Res(m)':^7}  "
      f"{'Min':>9} {'Max':>9} {'NaN count':>11} {'Nodata val':>12}")
print("-"*90)

all_ok = True
stats_ok = True
issues = []
valid_mask = None

for name, path in RASTER_FILES.items():

    if not path.exists():
        print(f"  {name:<22} ✗ FILE NOT FOUND: {path.name}")
        all_ok = False
        stats_ok = False
        issues.append(f"{name}: file not found")
        continue

    try:
        with rasterio.open(path) as src:
            crs_ok        = src.crs == ref_crs
            transform_ok  = src.transform == ref_transform
            shape_ok      = (src.height, src.width) == ref_shape
            aligned       = crs_ok and transform_ok and shape_ok
            will_resample = name in RESAMPLING_METHODS

            if not crs_ok:
                status = "✗ CRS MISMATCH"
                all_ok = False
                issues.append(f"{name}: CRS {src.crs} ≠ {ref_crs}")
            elif not aligned and not will_resample:
                status = "⚠ add to RESAMPLING?"
                all_ok = False
                issues.append(f"{name}: not aligned and not in RESAMPLING_METHODS")
            elif aligned:
                status = "✓ aligned"
            else:
                status = "~ will be resampled"

            arr   = src.read(1).astype("float32")
            nd    = src.nodata
            n_nan = int(np.isnan(arr).sum())
            v_min = float(np.nanmin(arr)) if not np.all(np.isnan(arr)) else float("nan")
            v_max = float(np.nanmax(arr)) if not np.all(np.isnan(arr)) else float("nan")

            finite = np.isfinite(arr)
            valid_mask = finite if valid_mask is None else (valid_mask & finite)

            print(f"  {name:<22} {status:<18} {src.res[0]:^7.1f}  "
                  f"{v_min:>9.3f} {v_max:>9.3f} {n_nan:>11,} {str(nd):>12}")

    except Exception as e:
        print(f"  {name:<22} ✗ ERROR OPENING: {e}")
        all_ok = False
        stats_ok = False
        issues.append(f"{name}: {e}")

print("-"*90)

if stats_ok and valid_mask is not None:
    n_total = valid_mask.size
    n_valid = int(valid_mask.sum())
    print(f"  Complete-case pool (all rasters non-NaN): {n_valid:,} px "
          f"({100 * n_valid / n_total:.1f}% of {n_total:,})")
    print("  ↑ number of samples the RF models will see before the boundary/water mask")
    print("-"*90)

#%% 3) Check boundary shapefile

print("\nMunicipal boundary shapefile:")
if not BOUNDARY_PATH.exists():
    print(f"  ✗ NOT FOUND: {BOUNDARY_PATH}")
    all_ok = False
    issues.append("boundary shapefile not found")
else:
    try:
        boundary  = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
        crs_match = boundary.crs == ref_crs
        print(f"  ✓ Found  |  {len(boundary)} feature(s)  "
              f"|  CRS compatible: {'✓' if crs_match else '✗ — will be reprojected'}")
        if not crs_match:
            print(f"    CRS boundary : {boundary.crs}")
            print(f"    CRS raster   : {ref_crs}")
    except Exception as e:
        print(f"  ✗ Error reading: {e}")
        all_ok = False
        issues.append(f"boundary: {e}")


#%% 4) Check census sector tables

print("\nCensus sector tables (built by 00_census_vulnerability.py):")
for _label, _path in (("GeoPackage", SECTORS_GPKG), ("Parquet", SECTORS_PATH)):
    if _path.exists():
        print(f"  ✓ {_label:<11} {_path.name}")
    else:
        print(f"  ✗ {_label:<11} NOT FOUND: {_path}")
        print("    Run 00_census_vulnerability.py first.")
        all_ok = False
        issues.append(f"{_label} census table not found")


#%% 5) Check / create outputs folder

print("\nOutputs folder:")
if not OUTPUT_DIR.exists():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  Created: {OUTPUT_DIR}")
else:
    print(f"  ✓ exists: {OUTPUT_DIR}")

#%% 6) Final verdict

print("\n" + "="*65)
if all_ok:
    print("✓ All checks passed.")
    print("  Next step: 02_boxplots.py")
    print("  Or directly: 04_CVblocks_TrainTestSplit.py")
else:
    print("✗ Problems found — fix before running the pipeline:")
    for issue in issues:
        print(f"  → {issue}")
print("="*65 + "\n")
