# -*- coding: utf-8 -*-
"""
02b_variogram_analysis.py -- UHI São Paulo 
==============================================
Empirical semivariograms for every model variable.
Estimates the autocorrelation range of each variable to guide the choice of
block size in the spatial cross-validation.

Methodology (Valavi et al., 2019 -- blockCV):
  -> Computes the empirical semivariogram for LST + all predictors
  -> GEOMETRIC lags from 300 m to 50 km 
  -> Recommends block_size >= median of the VALID ranges (uncensored and with
     R2 >= MIN_FIT_R2); censored values are lower bounds, not estimates, and do
     not enter the median
  -> Produces a grid of variograms and a CSV summary

Outputs -> outputs/0_preprocessing/
  variogram_grid.png            -- grid of semivariograms
  variogram_ranges.csv          -- estimated range per variable
  variogram_ranges_barchart.png -- sorted ranges + median

Author : Helio
Project: Detection and Typology of Urban Heat Islands -- São Paulo
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.features import rasterize as _rasterize
from shapely.ops import unary_union
from shapely.prepared import prep
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist

from config import (
    RASTER_FILES, TARGET, BOUNDARY_PATH, OUTPUT_DIR,
    RESAMPLING_METHODS, LABELS_SHORT
)

# =============================================================================
# PARAMETERS
# =============================================================================

N_SAMPLE       = 2_000     # sampled pixels (O(n^2) limit for pdist)
N_LAGS         = 40        # number of distance bins (geometric spacing)
MAX_DIST_M     = 50_000    # requested cap on the largest lag (meters)
MAX_DIST_FRAC  = 0.95      # ... and never beyond this fraction of the max pair distance
LAG_MIN_M      = 300       # first lag edge (~10 pixels at 30 m)
MIN_FIT_R2     = 0.5       # fits below this pseudo-R2 are reported but kept out of the median
SEED_VAR       = 42

np.random.seed(SEED_VAR)
rng = np.random.default_rng(SEED_VAR)

OUT_DIR = OUTPUT_DIR / "0_preprocessing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 150


VARIABLE_ORDER = [TARGET] + [name for name in RASTER_FILES if name != TARGET]

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def spherical_model(h, nugget, psill, range_):
    """Spherical variogram model.

    gamma(h) = nugget + psill * (1.5*h/range - 0.5*(h/range)^3)  for h < range
    gamma(h) = nugget + psill                                      for h >= range
    """
    h = np.asarray(h, dtype=float)
    ratio = h / range_
    result = np.where(
        h < range_,
        nugget + psill * (1.5 * ratio - 0.5 * ratio**3),
        nugget + psill
    )
    result[h < 0] = np.nan
    return result


def make_lag_edges(max_dist, n_lags=N_LAGS, lag_min=LAG_MIN_M):
    """Geometric (log-spaced) lag edges from `lag_min` to `max_dist`."""
    return np.geomspace(lag_min, max_dist, n_lags + 1)


def empirical_range(lag_centers, gamma, variance, frac=0.95, smooth=3):
    """Model-free practical range.

    First lag at which the smoothed empirical semivariogram reaches `frac` of the
    sample variance (the theoretical sill of a stationary field). Returns NaN when
    the sill is never reached inside the lag window -- then the autocorrelation
    length exceeds the analysis window and any fitted range is a lower bound
    rather than an estimate.
    """
    if not np.isfinite(variance) or variance <= 0:
        return np.nan
    g = pd.Series(gamma).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    reached = np.isfinite(g) & (g >= frac * variance)
    if not reached.any():
        return np.nan
    return float(lag_centers[int(np.argmax(reached))])


def empirical_variogram(coords_m, values, n_lags=N_LAGS, max_dist=MAX_DIST_M):
    """Compute empirical semivariogram by distance binning.

    Parameters
    ----------
    coords_m : ndarray (n, 2)  -- (x, y) coordinates in meters
    values   : ndarray (n,)    -- variable values
    n_lags   : int             -- number of distance bins
    max_dist : float           -- maximum distance considered (meters)

    Returns
    -------
    lag_centers : ndarray (n_lags,)  -- center distance of each bin
    gamma       : ndarray (n_lags,)  -- mean semivariance per bin
    n_pairs     : ndarray (n_lags,)  -- number of pairs per bin
    """
    dist_vec = pdist(coords_m, metric="euclidean")                     # (n*(n-1)/2,)
    diff_vec = pdist(values.reshape(-1, 1), metric="sqeuclidean")      # (z_i - z_j)^2

    bin_edges = make_lag_edges(max_dist, n_lags)
    lag_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])   # geometric bin centre

    gamma   = np.full(n_lags, np.nan)
    n_pairs = np.zeros(n_lags, dtype=int)

    for i in range(n_lags):
        mask = (dist_vec >= bin_edges[i]) & (dist_vec < bin_edges[i + 1])
        n_pairs[i] = mask.sum()
        if n_pairs[i] > 0:
            gamma[i] = 0.5 * diff_vec[mask].mean()

    return lag_centers, gamma, n_pairs


def fit_spherical(lag_centers, gamma, n_pairs, max_dist=MAX_DIST_M):
    """Fit spherical model to empirical variogram.

    Weights proportional to n_pairs (more pairs -> higher confidence).
    The range is searched in [LAG_MIN_M/2, 0.95*max_dist]; a fit resting on the
    upper bound is flagged as censored, i.e. "range >= max_dist", because the
    sill was still rising at the end of the lag window.

    Returns
    -------
    popt     : (nugget, psill, range)
    r2       : float  -- pseudo R^2 of fit
    range_m  : float  -- fitted range in meters
    sill_m   : float  -- nugget + psill
    censored : bool   -- True when the range sits on the upper search bound
    """
    valid = ~np.isnan(gamma) & (n_pairs > 0)
    if valid.sum() < 5:
        return (np.nan, np.nan, np.nan), np.nan, np.nan, np.nan, False

    h = lag_centers[valid]
    g = gamma[valid]
    w = n_pairs[valid].astype(float)

    # Initial guesses
    p0 = [0.0, np.ptp(g) * 0.95, np.percentile(h, 66)]
    range_ub = max_dist * 0.95

    try:
        popt, _ = curve_fit(
            spherical_model, h, g,
            p0=p0,
            sigma=1.0 / np.sqrt(w + 1),
            absolute_sigma=False,
            bounds=([0, 0, LAG_MIN_M / 2], [np.inf, np.inf, range_ub]),
            maxfev=5000,
        )
        nugget, psill, range_ = popt
        g_pred = spherical_model(h, *popt)
        ss_res = np.sum(w * (g - g_pred) ** 2)
        ss_tot = np.sum(w * (g - np.average(g, weights=w)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    except (RuntimeError, ValueError):
        return (np.nan, np.nan, np.nan), np.nan, np.nan, np.nan, False

    sill_m = nugget + psill if not np.isnan(nugget) else np.nan
    censored = bool(np.isfinite(range_) and range_ >= range_ub * 0.999)

    return (nugget, psill, range_), r2, range_, sill_m, censored


def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


# =============================================================================
# STEP 0 -- LOAD RASTERS + BOUNDARY
# =============================================================================

print("\n" + "=" * 65)
print("02b -- SEMIVARIOGRAM ANALYSIS -- UHI São Paulo")
print("=" * 65)

# -- Load LST as reference grid -----------------------------------------------
rasters, nodata_map = {}, {}
with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_transform = src.transform
    ref_crs = src.crs
    ref_shape = (src.height, src.width)
    rasters[TARGET] = src.read(1).astype("float32")
    nodata_map[TARGET] = src.nodata

pixel_size_m = abs(ref_transform.a)
print(f"\nPixel size: {pixel_size_m:.2f} m")
print(f"Reference grid: {ref_shape[1]} x {ref_shape[0]}")

# -- Load all predictors ------------------------------------------------------
all_vars = [v for v in VARIABLE_ORDER if v != TARGET]
for name in all_vars:
    with rasterio.open(RASTER_FILES[name]) as src:
        aligned = (
            src.crs == ref_crs
            and src.transform == ref_transform
            and src.shape == ref_shape
        )
        if aligned:
            rasters[name] = src.read(1).astype("float32")
            nodata_map[name] = src.nodata
            print(f"  {name:<22} aligned")
        else:
            vrt_opts = dict(
                crs=ref_crs, transform=ref_transform,
                width=ref_shape[1], height=ref_shape[0],
                resampling=RESAMPLING_METHODS.get(name),
            )
            with WarpedVRT(src, **vrt_opts) as vrt:
                rasters[name] = vrt.read(1).astype("float32")
                nodata_map[name] = src.nodata
            print(f"  {name:<22} resampled")

# -- SP boundary + mask -------------------------------------------------------
boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != ref_crs:
    boundary = boundary.to_crs(ref_crs)

boundary_union = unary_union(boundary.geometry)
boundary_prep = prep(boundary_union)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=ref_shape, transform=ref_transform,
    fill=0, dtype="uint8", all_touched=False,
).astype(bool)
print(f"SP mask: {sp_mask.sum():,} pixels ({sp_mask.mean() * 100:.1f}%)")

# =============================================================================
# STEP 1 -- BUILD VALID MASK + SAMPLE PIXELS
# =============================================================================

print("\nBuilding valid pixel mask ...")
valid_mask = np.ones(ref_shape, dtype=bool)
for name in VARIABLE_ORDER:
    arr = rasters[name]
    valid_mask &= ~np.isnan(arr)
    valid_mask &= ~_is_nodata(arr, nodata_map.get(name))

master_mask = valid_mask & sp_mask
n_valid = master_mask.sum()
print(f"Valid pixels inside SP: {n_valid:,}")

# -- Random sample ------------------------------------------------------------
rows_valid, cols_valid = np.where(master_mask)
n_available = len(rows_valid)
n_sample = min(N_SAMPLE, n_available)
idx_sample = rng.choice(n_available, size=n_sample, replace=False)

rows_s = rows_valid[idx_sample]
cols_s = cols_valid[idx_sample]

# Coordinates in meters (pixel center)
x_m = ref_transform.c + (cols_s + 0.5) * pixel_size_m
y_m = ref_transform.f - (rows_s + 0.5) * pixel_size_m
coords_m = np.column_stack([x_m, y_m])

print(f"Sample: {n_sample:,} pixels for variogram analysis")

# =============================================================================
# STEP 2 -- COMPUTE EMPIRICAL VARIOGRAMS FOR ALL VARIABLES
# =============================================================================

print("\n" + "=" * 65)
print("Computing empirical variograms ...")
print("=" * 65)

# Distance matrix computed once (same for all variables)
print("  Computing pairwise distance matrix (shared across variables) ...")
dist_vec = pdist(coords_m, metric="euclidean")

# Largest usable lag:
max_pair_m = float(dist_vec.max())
max_lag_m  = float(min(MAX_DIST_M, MAX_DIST_FRAC * max_pair_m))
print(f"  Max pair distance : {max_pair_m:,.0f} m")
print(f"  Lag window        : {LAG_MIN_M} m -> {max_lag_m:,.0f} m "
      f"({N_LAGS} geometric bins)")

# Fixed binning for all variables
bin_edges = make_lag_edges(max_lag_m)
lag_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])   # geometric bin centre

# Pre-compute bin masks for efficiency
pair_masks = {}
n_pairs_global = np.zeros(N_LAGS, dtype=int)
for b in range(N_LAGS):
    m = (dist_vec >= bin_edges[b]) & (dist_vec < bin_edges[b + 1])
    pair_masks[b] = m
    n_pairs_global[b] = m.sum()

print(f"  Pairs per bin     : first {n_pairs_global[0]:,} | "
      f"last {n_pairs_global[-1]:,} | median {int(np.median(n_pairs_global)):,}")

# Compute variogram for each variable
results = {}  # {var_name: {gamma, popt, r2, range_m, sill_m, censored, emp_range_m}}

for var_name in VARIABLE_ORDER:
    vals = rasters[var_name][rows_s, cols_s].astype("float64")
    diff_vec = pdist(vals.reshape(-1, 1), metric="sqeuclidean")

    gamma = np.full(N_LAGS, np.nan)
    for b in range(N_LAGS):
        if n_pairs_global[b] > 0:
            gamma[b] = 0.5 * diff_vec[pair_masks[b]].mean()

    popt, r2, range_m, sill_m, censored = fit_spherical(
        lag_centers, gamma, n_pairs_global, max_dist=max_lag_m
    )
    emp_range_m = empirical_range(lag_centers, gamma, float(np.var(vals)))
    results[var_name] = {
        "gamma": gamma,
        "popt": popt,
        "r2": r2,
        "range_m": range_m,
        "sill_m": sill_m,
        "censored": censored,
        "emp_range_m": emp_range_m,
    }

    if np.isnan(range_m):
        status = "FAILED"
    elif censored:
        status = "CENSORED"
    elif r2 < MIN_FIT_R2:
        status = "POOR FIT"
    else:
        status = "OK"
    print(f"  {var_name:<22} range={range_m:>8.1f} m  sill={sill_m:>8.3f}  "
          f"R2={r2:>6.3f}  emp={emp_range_m:>8.0f}  [{status}]")

# =============================================================================
# STEP 3 -- SUMMARY TABLE
# =============================================================================

print("\n" + "=" * 65)
print("SUMMARY -- Variogram Ranges")
print("=" * 65)

rows_summary = []
for var_name in VARIABLE_ORDER:
    r = results[var_name]
    rows_summary.append({
        "variable": var_name,
        "label": LABELS_SHORT.get(var_name, var_name),
        "range_m": round(r["range_m"], 1) if np.isfinite(r["range_m"]) else np.nan,
        "sill": round(r["sill_m"], 4) if np.isfinite(r["sill_m"]) else np.nan,
        "r2": round(r["r2"], 4) if np.isfinite(r["r2"]) else np.nan,
        "censored": r["censored"],
        "emp_range_m": round(r["emp_range_m"], 0) if np.isfinite(r["emp_range_m"]) else np.nan,
    })

df_summary = pd.DataFrame(rows_summary)
df_summary = df_summary.sort_values("range_m", ascending=False, na_position="last")

# Only uncensored, well-fitted ranges enter the aggregate: a value resting on the
# search bound is a lower bound, so averaging it biases the median downwards.
fit_ok    = df_summary["range_m"].notna() & (df_summary["r2"] >= MIN_FIT_R2)
fit_valid = fit_ok & ~df_summary["censored"]
excluded  = df_summary.loc[~fit_valid]

median_range_m = df_summary.loc[fit_valid, "range_m"].median()

print(df_summary.to_string(index=False))
print(f"\n{'='*65}")
print(f"Lag window              : {LAG_MIN_M} m -> {max_lag_m:,.0f} m "
      f"(cap {MAX_DIST_M:,} m, {MAX_DIST_FRAC:.0%} of max pair distance)")
print(f"Fits used in the median : {int(fit_valid.sum())} / {len(df_summary)}")
if len(excluded):
    print(f"Excluded (censored at the lag cap, or R2 < {MIN_FIT_R2}):")
    for _, e in excluded.iterrows():
        if e["censored"]:
            why = f"censored -> range >= {e['range_m']:.0f} m"
        elif pd.isna(e["range_m"]):
            why = "fit failed"
        else:
            why = f"R2 = {e['r2']:.3f}"
        print(f"   - {e['variable']:<20} {why}")

if np.isfinite(median_range_m):
    print(f"\nMEDIAN autocorrelation range (valid fits): {median_range_m:.0f} m")
    print(f"Recommended block size:                    >= {median_range_m:.0f} m")
    print(f"Recommended buffer:                        >= {median_range_m * 0.3:.0f} m (30%)")
else:
    print("\nNo uncensored fit: the autocorrelation range exceeds the lag window for")
    print("every variable -> block size cannot be derived a priori from the variogram.")

lst_row = df_summary.loc[df_summary["variable"] == TARGET]
if len(lst_row):
    lr = lst_row.iloc[0]
    tag = "  [CENSORED: >= this value]" if lr["censored"] else ""
    print(f"\nTarget {TARGET}: range = {lr['range_m']:.0f} m{tag} | "
          f"R2 = {lr['r2']:.3f} | empirical = {lr['emp_range_m']}")

# Feasibility check against the study area extent
xmin, ymin, xmax, ymax = boundary_union.bounds
ext_w, ext_h = (xmax - xmin) / 1000.0, (ymax - ymin) / 1000.0
print(f"Study area extent       : {ext_w:.1f} x {ext_h:.1f} km")
if np.isfinite(median_range_m):
    n_cols = int(ext_w * 1000.0 // median_range_m)
    n_rows = int(ext_h * 1000.0 // median_range_m)
    print(f"A {median_range_m/1000:.1f} km grid gives ~{n_cols} x {n_rows} = "
          f"{n_cols * n_rows} cells over the bounding box "
          f"(fewer land fully inside the boundary).")
    if n_cols * n_rows < 50:
        print("WARNING: too few blocks for a stable k-fold spatial CV -- the a priori")
        print("rule cannot be satisfied in this study area. Use the largest feasible")
        print("block size and report the residual optimism as a limitation.")
print(f"{'='*65}")

# Save CSV
csv_path = OUT_DIR / "variogram_ranges.csv"
df_summary.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# =============================================================================
# STEP 4 -- PLOT VARIOGRAM GRID (one panel per variable, 2 columns)
# =============================================================================

print("\nPlotting variogram grid ...")

N_COLS = 2
N_ROWS = int(np.ceil(len(VARIABLE_ORDER) / N_COLS))

fig = plt.figure(figsize=(14, 2.6 * N_ROWS))
gs = gridspec.GridSpec(N_ROWS, N_COLS, figure=fig, hspace=0.45, wspace=0.30)

for idx, var_name in enumerate(VARIABLE_ORDER):
    r = results[var_name]
    row, col = divmod(idx, N_COLS)
    ax = fig.add_subplot(gs[row, col])

    gamma = r["gamma"]
    valid = ~np.isnan(gamma)

    # Empirical points
    ax.scatter(lag_centers[valid], gamma[valid],
               s=n_pairs_global[valid] / n_pairs_global[valid].max() * 40 + 4,
               c="steelblue", edgecolors="none", alpha=0.7, zorder=5)

    # Fitted spherical model (dotted when the range is censored at the lag cap)
    if not np.isnan(r["range_m"]):
        h_fit = np.linspace(0, max_lag_m, 200)
        g_fit = spherical_model(h_fit, *r["popt"])
        ax.plot(h_fit, g_fit, "r:" if r["censored"] else "r-",
                linewidth=2, alpha=0.8, zorder=4)
        ax.axvline(r["range_m"], color="red", linestyle="--", linewidth=1.2, alpha=0.6)

    # Annotations
    label = LABELS_SHORT.get(var_name, var_name)
    ax.set_title(label, fontweight="bold", fontsize=10)
    ax.set_xlabel("Distance (m)", fontsize=8)
    ax.set_ylabel("Semivariance", fontsize=8)
    ax.set_xscale("log")
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)

    # Range annotation
    if not np.isnan(r["range_m"]):
        rtxt = (f">= {r['range_m']:.0f} m (censored)"
                if r["censored"] else f"{r['range_m']:.0f} m")
        ax.text(0.97, 0.92,
                f"range {rtxt}\nsill = {r['sill_m']:.3f}\nR2 = {r['r2']:.3f}",
                transform=ax.transAxes, fontsize=7,
                verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.85))

median_txt = (f"{median_range_m:.0f} m" if np.isfinite(median_range_m)
              else "unresolved")
fig.suptitle(
    f"Empirical Semivariograms with Spherical Model Fit\n"
    f"Target: {TARGET} + {len(VARIABLE_ORDER) - 1} Predictors | "
    f"Lag window {LAG_MIN_M} m - {max_lag_m:,.0f} m | "
    f"Median range (valid fits) = {median_txt}",
    fontweight="bold", fontsize=13, y=0.995
)

png_path = OUT_DIR / "variogram_grid.png"
fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {png_path}")

# =============================================================================
# STEP 5 -- BAR CHART OF RANGES
# =============================================================================

fig2, ax2 = plt.subplots(figsize=(12, 6))

df_plot = df_summary.dropna(subset=["range_m"]).sort_values("range_m")
colors = ["crimson" if v == "LST" else "steelblue" for v in df_plot["variable"]]

bars = ax2.barh(range(len(df_plot)), df_plot["range_m"], color=colors, edgecolor="gray", linewidth=0.5)
for bar, cens in zip(bars, df_plot["censored"]):
    if cens:
        bar.set_hatch("//")
        bar.set_alpha(0.55)
ax2.set_yticks(range(len(df_plot)))
ax2.set_yticklabels(df_plot["label"], fontsize=9)
ax2.set_xlabel("Autocorrelation Range (m)", fontsize=11)
ax2.axvline(max_lag_m, color="black", linestyle=":", linewidth=1.2, alpha=0.8)

# Annotate median (valid, uncensored fits only)
if np.isfinite(median_range_m):
    ax2.axvline(median_range_m, color="gray", linestyle="--", linewidth=1.5, alpha=0.6)
    ax2.annotate(
        f"MEDIAN = {median_range_m:.0f} m (valid fits only)\n"
        f"(recommended block >= {median_range_m:.0f} m)",
        xy=(median_range_m, len(df_plot) - 0.5),
        fontsize=9, fontweight="bold",
        color="gray",
        ha="left", va="top"
    )

ax2.set_title(
    f"Variogram Range by Variable (Spherical Model Fit)\n"
    f"n = {n_sample:,} pixels | lag cap = {max_lag_m:,.0f} m | "
    f"hatched = censored (range >= cap)",
    fontweight="bold", fontsize=12
)
ax2.grid(axis="x", alpha=0.3)
plt.tight_layout()

bar_path = OUT_DIR / "variogram_ranges_barchart.png"
fig2.savefig(bar_path, dpi=DPI, bbox_inches="tight")
plt.close(fig2)
print(f"Saved: {bar_path}")

print("\nDone. Use the median of the VALID (uncensored, R2 >= "
      f"{MIN_FIT_R2}) ranges to set BLOCK_SIZE_M in 04_CVblocks_TrainTestSplit.py.")
