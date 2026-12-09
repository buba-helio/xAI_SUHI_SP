# -*- coding: utf-8 -*-
"""
07b_shap_figures.py — SHAP figures and summary tables (UHI São Paulo)
=====================================================================
It reads the npz
written by 07_shap_field.py and never touches the model: no TreeExplainer runs
here, so the figures always match the field on disk.

Three scopes, one code path
  municipality   mean |SHAP| table + trend   (whole city, rural included)
  urban          mean |SHAP| bar, beeswarm, table, trend (PDE 2014 urban zone)
  urban hot      signed contribution bar + waterfall for SUHII > 1 pixels
  urban all      signed contribution bar + waterfall for every urban pixel

Feature values are needed by the beeswarm, the trend bins and by the
"variable = value" labels; they are read from the rasters at the pixels the npz
already lists (same convention as script 04, see config.NODATA_FILL), so the
field is never recomputed.

Inputs
  outputs/3_shap_analysis/shap_full_urban_{MODEL}.npz          (07_shap_field)
  outputs/3_shap_analysis/shap_full_municipality_{MODEL}.npz   (07_shap_field)
  data/*.tif — the predictor rasters (config.RASTER_FILES)

Outputs → outputs/3_shap_analysis/
  shap_impact_{MODEL}.csv                       mean |SHAP|, municipality
  shap_trend_{MODEL}.png / .csv / _bins.csv     trend, municipality
  shap_bar_{MODEL}_URBANO.png                   mean |SHAP| bar, urban
  shap_beeswarm_{MODEL}_URBANO.png              beeswarm, urban
  shap_impact_{MODEL}_URBANO.csv                mean |SHAP|, urban
  shap_trend_{MODEL}_URBANO.png / .csv / _bins.csv
  shap_barplot_all_urban_{MODEL}.png            signed bar, all urban pixels
  shap_waterfall_all_urban_{MODEL}.png          waterfall, all urban pixels
  shap_all_suhis.png                            signed bar, SUHII > 1 pixels
  shap_all_suhis_waterfall.png                  waterfall, SUHII > 1 pixels

Author : Helio
Project: Detection and Typology of Urban Heat Islands — São Paulo
"""

import sys
import gc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.ndimage import uniform_filter1d
import shap as shap_lib

from config import (RASTER_FILES, OUTPUT_DIR, SEED, LABELS_SHORT, MODEL_NAME,
                    MODEL_LABEL, NODATA_FILL)

# Windows consoles often default to a legacy code page that cannot encode the
# °C / σ / Σ glyphs printed below — force UTF-8 and degrade instead of raising.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("\n" + "="*65)
print(f"07b — SHAP FIGURES — UHI São Paulo ({MODEL_NAME})")
print("="*65)


# =============================================================================
#%% 1) PARAMETERS
# =============================================================================

N_FIG_PX        = 40_000    # pixels behind the beeswarm and the trend bins
SUHII_K         = 1.0       # SUHII > 1  ⇔  LST > urban mean + 1σ
THRESHOLD_REF_C = 41.9      # THRESHOLD_C of 12_prioritization — cross-check only

SHAP_DIR = OUTPUT_DIR / "3_shap_analysis"
NPZ_DIR  = SHAP_DIR
OUT_DIR  = SHAP_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)

print(f"\n  Model          : {MODEL_NAME}  ({MODEL_LABEL})")
print(f"  Figure sample  : {N_FIG_PX:,} px")
print(f"  Input          : {NPZ_DIR}")
print(f"  Output         : {OUT_DIR}")


# =============================================================================
#%% 2) HELPERS — FIELD, FEATURE VALUES, SUBSAMPLE
# =============================================================================

def load_field(scope):
    """npz of one scope, plus the two validity masks described in the header."""
    path = NPZ_DIR / f"shap_full_{scope}_{MODEL_NAME}.npz"
    if not path.exists():
        raise FileNotFoundError(f"\n  {path} not found.\n"
                                "  Run 07_shap_field.py first.")

    print(f"\nLoading {path.name} ...")
    with np.load(path, allow_pickle=True) as d:
        field = {
            "shap_vals":     d["shap_vals"],
            "rows":          d["rows"].astype("int32"),
            "cols":          d["cols"].astype("int32"),
            "lst":           d["lst"].astype("float64"),
            "feature_names": [str(f) for f in d["feature_names"]],
            "base_value":    float(d["base_value"]),
        }
    shap_ok = np.isfinite(field["shap_vals"]).all(axis=1)
    lst_ok  = np.isfinite(field["lst"])
    field["shap_ok"] = shap_ok
    field["both_ok"] = shap_ok & lst_ok
    print(f"  pixels            : {len(field['rows']):,}")
    print(f"  with finite SHAP  : {int(shap_ok.sum()):,}")
    print(f"  with SHAP and LST : {int(field['both_ok'].sum()):,}")
    return field


def feature_values(rows, cols, feature_names):
    """Covariate values at the given pixels, read from the predictor rasters."""
    X = np.zeros((len(rows), len(feature_names)), dtype="float32")
    for fi, feat in enumerate(feature_names):
        with rasterio.open(RASTER_FILES[feat]) as src:
            arr = src.read(1).astype("float32")
        # built-up height is 0 outside the built-up area instead of nodata.
        fill = NODATA_FILL.get(feat)
        if fill is not None:
            arr[~np.isfinite(arr)] = fill
        X[:, fi] = arr[rows, cols]
        del arr
    return X


def subsample(field, mask, n_max=N_FIG_PX):
    """Deterministic sample of the rows where `mask` is True."""
    idx = np.flatnonzero(mask)
    if len(idx) > n_max:
        idx = rng.choice(idx, n_max, replace=False)
        idx.sort()
    return idx


# =============================================================================
#%% 3) PLOT HELPERS
# =============================================================================

def _importance_bar(mean_abs, labels, title, out_path):
    """Ranked |SHAP| bar (one colour for the leading variable)."""
    order = np.argsort(mean_abs)[::-1]
    colors = ["#d62728" if i == 0 else "steelblue" for i in range(len(mean_abs))]
    fig_w = max(6.0, 0.6 * len(labels))
    fig_h = fig_w * 3 / 4

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.barh([labels[i] for i in order[::-1]], mean_abs[order[::-1]],
            color=colors[::-1], alpha=0.85)
    ax.set_xlabel("Mean |SHAP| (°C)", fontsize=10)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    fig.suptitle(title, fontweight="bold", fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path.name}")


def _signed_bar(mean_shap, feat_mean, labels, order, title, out_path, ylim=None):
    """Signed mean SHAP per variable, labelled with the mean covariate value."""
    vals = mean_shap[order]
    names_val = [f"{labels[i]} = {feat_mean[i]:.3f}" for i in order]

    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.barh(range(len(order)), vals,
            color=["#d62728" if v >= 0 else "steelblue" for v in vals], alpha=0.9)
    for k, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), k, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(names_val, fontsize=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.margins(x=0.18)
    ax.set_xlabel("Mean signed SHAP (°C)", fontsize=8)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path.name}")


def _waterfall(mean_shap, labels, order, base_value, pred_mean, title, out_path,
               ylim=None):
    """Cascade from the base value to the mean predicted LST."""
    vals = mean_shap[order]
    names = [labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    running = base_value
    for k, v in enumerate(vals):
        v = float(v)
        ax.barh(k, abs(v), left=running if v >= 0 else running + v,
                color="#d62728" if v >= 0 else "steelblue", alpha=0.9, height=0.62)
        ax.text(running + v + (0.02 if v >= 0 else -0.02), k, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=7)
        running += v

    ax.axvline(base_value, color="0.45", linestyle=":", linewidth=1.0,
               label=f"base = {base_value:.2f} °C")
    ax.axvline(pred_mean, color="black", linestyle="--", linewidth=1.0,
               label=f"mean prediction = {pred_mean:.2f} °C")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(names, fontsize=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.margins(x=0.16)
    ax.set_xlabel("LST (°C)", fontsize=8)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path.name}")


def _beeswarm(shap_vals, X, base_value, labels, title, out_path):
    exp = shap_lib.Explanation(values=shap_vals, base_values=base_value,
                               data=X, feature_names=labels)
    shap_lib.plots.beeswarm(exp, max_display=len(labels), show=False,
                            order=shap_lib.Explanation.abs.mean(0))
    fig = plt.gcf()
    fig.set_size_inches(max(6.0, 0.6 * len(labels)),
                        max(6.0, 0.6 * len(labels)) * 3 / 4)
    for ax in fig.axes:
        xl = ax.get_xlabel()
        if "SHAP" in xl or "impact" in xl.lower():
            ax.set_xlabel("SHAP value (impact on model)", fontsize=8)
    fig.suptitle(title, fontweight="bold", fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path.name}")


def _impact_table(shap_vals, feature_names, labels, out_path):
    """Mean |SHAP|, its spread, the signed mean and the share of warming pixels."""
    table = pd.DataFrame({
        "variable":              labels,
        "feature":               feature_names,
        "mean_abs_impact_degC":  np.round(np.abs(shap_vals).mean(axis=0), 4),
        "std_abs_impact_degC":   np.round(np.abs(shap_vals).std(axis=0), 4),
        "mean_raw_impact_degC":  np.round(shap_vals.mean(axis=0), 4),
        "share_warming":         np.round((shap_vals > 0).mean(axis=0), 4),
    }).sort_values("mean_abs_impact_degC", ascending=False)
    table.to_csv(out_path, index=False)
    print(f"\n{table.to_string(index=False)}")
    print(f"  {out_path.name}")


# =============================================================================
#%% 4) TREND HELPER — MEAN SHAP vs COVARIATE VALUE
# =============================================================================

def _log_ticks(lo, hi, max_ticks=12):
    """Tick values inside [lo, hi] for a log axis (1-2-3-5-7 ladder).

    LogLocator can place ticks outside the view window, which leaves narrow
    panels with a single label; this keeps every label visible while still
    giving several references per decade."""
    d0 = int(np.floor(np.log10(lo)))
    d1 = int(np.ceil(np.log10(hi)))
    ladder = [m * 10.0 ** d for d in range(d0, d1 + 1) for m in (1, 2, 3, 5, 7)]
    ladder = [v for v in ladder if lo <= v <= hi]
    if len(ladder) <= max_ticks:
        return ladder
    pos = np.linspace(0, len(ladder) - 1, max_ticks)
    return sorted({ladder[int(round(p))] for p in pos})


# Display order: built-up → vegetation → albedo → terrain.
DISPLAY_ORDER = ["BuildUpHeight", "BuiltUpSurface", "TreeCanopyCover",
                 "NonTreeVegCover", "Albedo", "DEM", "CosAspect", "Slope"]


def feature_order_of(feature_names):
    """Positions of DISPLAY_ORDER inside ``feature_names``; unknown names skipped."""
    return [feature_names.index(f) for f in DISPLAY_ORDER if f in feature_names]


def _plot_shap_trend(shap_vals, X_data, feature_names, labels_short,
                     out_dir, model_name, suffix="", title_suffix="",
                     feature_order=None, band_type="iqr", count_scale="log"):
    """Mean SHAP trend per variable: binned mean SHAP vs feature value.

    band_type   : 'iqr' → P25–P75 band (default), 'std' → ±1σ band
    count_scale : 'log' (default) | 'linear' — pixel-count axis only;
                  the SHAP axis is always linear.
    """
    if feature_order is not None:
        shap_vals = shap_vals[:, feature_order]
        X_data = X_data[:, feature_order]
        feature_names = [feature_names[i] for i in feature_order]
        labels_short = [labels_short[i] for i in feature_order]
    n_features = len(feature_names)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))

    print(f"\nMean SHAP Trend {title_suffix}:")

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 4))
    axes = axes.flatten()

    trend_info = []
    bin_records = []
    ax2_by_ax = {}

    for fi in range(n_features):
        ax = axes[fi]
        fv = X_data[:, fi]
        sv = shap_vals[:, fi]

        n_bins = 50
        p1, p99 = np.percentile(fv, 1), np.percentile(fv, 99)
        if p99 <= p1:
            ax.text(0.5, 0.5, 'no variation', transform=ax.transAxes, ha='center')
            continue
        bins = np.linspace(p1, p99, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_means = np.full(n_bins, np.nan)
        bin_stds  = np.full(n_bins, np.nan)
        bin_p25   = np.full(n_bins, np.nan)
        bin_p75   = np.full(n_bins, np.nan)
        bin_counts = np.zeros(n_bins, dtype=int)
        for b in range(n_bins):
            mask = (fv >= bins[b]) & (fv < bins[b + 1])
            bin_counts[b] = int(mask.sum())
            if mask.sum() >= 3:
                vals = sv[mask]
                bin_means[b] = np.mean(vals)
                bin_stds[b]  = np.std(vals)
                bin_p25[b]   = np.percentile(vals, 25)
                bin_p75[b]   = np.percentile(vals, 75)

        valid = ~np.isnan(bin_means)
        if valid.sum() < 4:
            ax.text(0.5, 0.5, 'insufficient data', transform=ax.transAxes, ha='center')
            continue
        filled = np.nan_to_num(bin_means, nan=np.nanmean(bin_means[valid]))
        smooth = uniform_filter1d(filled, size=5, mode='nearest')

        # Band: ±1σ or P25–P75
        if band_type == "iqr":
            p25_filled = np.nan_to_num(bin_p25, nan=np.nanmean(bin_p25[valid]))
            p75_filled = np.nan_to_num(bin_p75, nan=np.nanmean(bin_p75[valid]))
            low  = uniform_filter1d(p25_filled, size=5, mode='nearest')
            high = uniform_filter1d(p75_filled, size=5, mode='nearest')
            band_label = 'IQR (P25\u2013P75)'
        else:  # std
            std_filled = np.nan_to_num(bin_stds, nan=np.nanmean(bin_stds[valid]))
            smooth_std = uniform_filter1d(std_filled, size=5, mode='nearest')
            low  = smooth - smooth_std
            high = smooth + smooth_std
            band_label = '\u00b11\u03c3 band'

        ax.fill_between(bin_centers, low, high,
                        color='steelblue', alpha=0.12, linewidth=0,
                        label=band_label)
        ax.plot(bin_centers, smooth, color='steelblue', linewidth=1.5,
                label='Mean SHAP')
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

        # Data availability per bin (right axis): pixels per bin on a log
        # scale; the SHAP axis above stays linear.
        share_pct = 100.0 * bin_counts / len(fv)
        counts_raw = bin_counts.astype(float)
        unit = 'Pixels per bin'

        ax2 = ax.twinx()
        if count_scale == "log":
            pos = counts_raw[counts_raw > 0]
            base = pos.min() * 0.7 if pos.size else 0.7
            top = max(pos.max() if pos.size else 1.0, base * 10.0) * 1.8
            counts_plot = np.where(counts_raw > 0, counts_raw, np.nan)
            ax2.set_yscale('log')
            ax2.fill_between(bin_centers, base,
                             np.nan_to_num(counts_plot, nan=base), step='mid',
                             color='darkorange', alpha=0.16, linewidth=0)
            ax2.yaxis.set_major_locator(
                mticker.FixedLocator(_log_ticks(base, top)))
            ax2.yaxis.set_minor_locator(mticker.NullLocator())
            count_label = f'{unit} (log)'
        else:
            base = 0.0
            top = counts_raw.max() * 1.15 if counts_raw.size else 1.0
            counts_plot = counts_raw
            ax2.fill_between(bin_centers, base, counts_plot, step='mid',
                             color='darkorange', alpha=0.16, linewidth=0)
            ax2.yaxis.set_major_locator(mticker.MaxNLocator(nbins=9))
            count_label = unit

        ax2.step(bin_centers, counts_plot, where='mid', color='darkorange',
                 linewidth=0.9, label=count_label)
        ax2.set_ylim(base, top)
        ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:,.0f}'))
        ax2.tick_params(axis='y', labelsize=5, colors='darkorange',
                        length=2, pad=1)
        ax2.set_ylabel(count_label, fontsize=5.5,
                       color='darkorange', labelpad=1)
        ax2.spines['right'].set_color('darkorange')
        ax2.spines['right'].set_linewidth(0.6)
        ax2_by_ax[ax] = ax2

        # twinx draws above ax: raise the trend so its band/line stay on top
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        ax.text(0.02, 0.97, f"n = {len(fv):,}", transform=ax.transAxes,
                fontsize=5, va='top', color='0.35')

        # Crossing point (SHAP=0) — compute but don't plot
        signs = np.sign(smooth)
        cross_val = None
        for b in range(len(signs) - 1):
            if signs[b] != 0 and signs[b + 1] != 0 and signs[b] != signs[b + 1]:
                frac = abs(smooth[b]) / (abs(smooth[b]) + abs(smooth[b + 1]))
                cross_val = bin_centers[b] + frac * (bin_centers[b + 1] - bin_centers[b])
                break

        # Marginal efficiency (negative derivative = marginal cooling)
        deriv = -np.gradient(smooth, bin_centers)
        idx_peak = int(np.argmax(deriv))
        peak_val = bin_centers[idx_peak]

        ax.set_xlabel(labels_short[fi], fontsize=7)
        ax.set_ylabel('Mean SHAP (°C)', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2)

        trend_info.append({
            'feature':               feature_names[fi],
            'label':                 labels_short[fi],
            'crossing_val':          np.round(cross_val, 4) if cross_val is not None else np.nan,
            'peak_efficiency_val':   np.round(peak_val, 4),
            'peak_efficiency_degC_per_unit': np.round(deriv[idx_peak], 4),
            'n_total':               int(len(fv)),
            'n_bins_ge3':            int(valid.sum()),
            'n_outside_p1_p99':      int(len(fv) - bin_counts.sum()),
        })
        bin_records.append(pd.DataFrame({
            'feature':    feature_names[fi],
            'label':      labels_short[fi],
            'bin_center': np.round(bin_centers, 4),
            'n_samples':  bin_counts,
            'share_pct':  np.round(share_pct, 4),
            'mean_shap':  np.round(bin_means, 4),
        }))
        print(f"  {labels_short[fi]:>20s}  cross={cross_val!s:>12s}  "
              f"peak_eff={peak_val:.4f}  ({deriv[idx_peak]:+.4f}°C/unit)")

    for fi in range(n_features, len(axes)):
        axes[fi].set_visible(False)

    # Legend on first subplot only
    twin = ax2_by_ax.get(axes[0])
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = twin.get_legend_handles_labels() if twin is not None else ([], [])
    axes[0].legend(h1 + h2, l1 + l2, loc='upper right', fontsize=5.5,
                   framealpha=0.8, handlelength=1.2, borderpad=0.4)

    fig.suptitle(f'Mean SHAP Trend {title_suffix}',
                 fontweight='bold', fontsize=11)
    plt.tight_layout()
    png_name = f"shap_trend_{model_name}{suffix}.png"
    fig.savefig(out_dir / png_name, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {png_name}")

    csv_name = f"shap_trend_{model_name}{suffix}.csv"
    pd.DataFrame(trend_info).to_csv(out_dir / csv_name, index=False)
    print(f"  Saved: {csv_name}")

    if bin_records:
        csv_bins = f"shap_trend_bins_{model_name}{suffix}.csv"
        pd.concat(bin_records, ignore_index=True).to_csv(
            out_dir / csv_bins, index=False)
        print(f"  Saved: {csv_bins}")


# =============================================================================
#%% 5) MUNICIPALITY — MEAN |SHAP| TABLE + TREND
# =============================================================================

mun = load_field("municipality")
feat_names   = mun["feature_names"]
labels_short = [LABELS_SHORT.get(f, f) for f in feat_names]
FEATURE_ORDER = feature_order_of(feat_names)

print("\n" + "="*65)
print("  MUNICIPALITY — MEAN |SHAP|")
print("="*65)
_valid = mun["shap_ok"]
_impact_table(mun["shap_vals"][_valid], feat_names, labels_short,
              OUT_DIR / f"shap_impact_{MODEL_NAME}.csv")

print("\nMunicipality trend ...")
_idx = subsample(mun, _valid)
_plot_shap_trend(mun["shap_vals"][_idx], feature_values(mun["rows"][_idx],
                                                        mun["cols"][_idx],
                                                        feat_names),
                 feat_names, labels_short, OUT_DIR, MODEL_NAME,
                 suffix="", title_suffix="(municipality of São Paulo)",
                 feature_order=FEATURE_ORDER)

del mun, _idx, _valid
gc.collect()


# =============================================================================
#%% 6) URBAN — MEAN |SHAP| BAR, BEESWARM, TABLE, TREND
# =============================================================================

urban = load_field("urban")
feat_names   = urban["feature_names"]
labels_short = [LABELS_SHORT.get(f, f) for f in feat_names]
FEATURE_ORDER = feature_order_of(feat_names)
n_features    = len(feat_names)

print("\n" + "="*65)
print("  URBAN — IMPORTANCE (mean |SHAP|)")
print("="*65)

urb_ok     = urban["shap_ok"]
shap_valid = urban["shap_vals"][urb_ok]
n_urb_ok   = int(urb_ok.sum())
mean_abs   = np.abs(shap_valid).mean(axis=0)

_importance_bar(mean_abs, labels_short,
                f"Importance — Urban | {MODEL_LABEL} ({n_urb_ok:,} urban pixels)",
                OUT_DIR / f"shap_bar_{MODEL_NAME}_URBANO.png")

print("\nUrban beeswarm ...")
_idx = subsample(urban, urb_ok)
X_sample = feature_values(urban["rows"][_idx], urban["cols"][_idx], feat_names)
_beeswarm(urban["shap_vals"][_idx], X_sample, urban["base_value"], labels_short,
          f"Beeswarm — Urban | {MODEL_LABEL} ({len(_idx):,} of {n_urb_ok:,} pixels)",
          OUT_DIR / f"shap_beeswarm_{MODEL_NAME}_URBANO.png")

_impact_table(shap_valid, feat_names, labels_short,
              OUT_DIR / f"shap_impact_{MODEL_NAME}_URBANO.csv")

print("\nUrban trend ...")
_plot_shap_trend(urban["shap_vals"][_idx], X_sample, feat_names, labels_short,
                 OUT_DIR, MODEL_NAME, suffix="_URBANO",
                 title_suffix="(urban zone)", feature_order=FEATURE_ORDER)

del _idx, X_sample, shap_valid
gc.collect()


# =============================================================================
#%% 7) URBAN — SIGNED CONTRIBUTION, ALL URBAN PIXELS
# =============================================================================

print("\n" + "="*65)
print("  URBAN — SIGNED CONTRIBUTION (all urban pixels)")
print("="*65)

both    = urban["both_ok"]
sv_both = urban["shap_vals"][both]
lst_both = urban["lst"][both]
n_valid  = int(both.sum())

mean_shap = sv_both.mean(axis=0)
feat_mean = feature_values(urban["rows"][both], urban["cols"][both],
                           feat_names).mean(axis=0)
lst_mean  = float(lst_both.mean())
# SHAP is additive and the mean is linear: base + Σ(mean SHAP) = mean prediction.
pred_mean = urban["base_value"] + float(mean_shap.sum())

print(f"  pixels={n_valid:,} | mean LST={lst_mean:.2f} °C | "
      f"base + Σ mean SHAP = {pred_mean:.2f} °C")

order = np.argsort(mean_shap)          # largest contribution at the top
_signed_bar(mean_shap, feat_mean, labels_short, order,
            f"SHAP contribution — all urban pixels (n = {n_valid:,})\n"
            f"mean LST = {lst_mean:.2f} °C",
            OUT_DIR / f"shap_barplot_all_urban_{MODEL_NAME}.png")

_waterfall(mean_shap, labels_short, order, urban["base_value"], pred_mean,
           f"SHAP waterfall — average urban pixel (n = {n_valid:,})\n"
           "base value + Σ mean SHAP = mean predicted LST",
           OUT_DIR / f"shap_waterfall_all_urban_{MODEL_NAME}.png")

del sv_both, lst_both, mean_shap, feat_mean
gc.collect()


# =============================================================================
#%% 8) URBAN — SIGNED CONTRIBUTION, HEAT ISLANDS (SUHII > 1)
# =============================================================================

print("\n" + "="*65)
print(f"  URBAN — HEAT ISLANDS (SUHII > {SUHII_K:g})")
print("="*65)

both     = urban["both_ok"]
sv_both  = urban["shap_vals"][both]
lst_both = urban["lst"][both]
n_urban  = len(lst_both)

mean_u = float(lst_both.mean())
sd_u   = float(lst_both.std())
thr    = mean_u + SUHII_K * sd_u
hot    = lst_both > thr
n_hot  = int(hot.sum())

print(f"  Urban pixels       : {n_urban:,}  (mean LST {mean_u:.2f} °C, "
      f"σ {sd_u:.2f} °C)")
print(f"  SUHII > {SUHII_K:g} threshold : {thr:.2f} °C  "
      f"(THRESHOLD_C of the pipeline = {THRESHOLD_REF_C:g} °C, "
      f"Δ {abs(thr - THRESHOLD_REF_C):.2f} °C)")
print(f"  Pixels above it    : {n_hot:,}  "
      f"({n_hot / n_urban * 100:.1f}% of the urban area)")
if n_hot == 0:
    raise RuntimeError("No pixel above the SUHII threshold — check the LST field.")

mean_shap_hot = sv_both[hot].mean(axis=0)
lst_hot       = float(lst_both[hot].mean())
pred_hot      = urban["base_value"] + float(mean_shap_hot.sum())
feat_mean_hot = feature_values(urban["rows"][both][hot],
                               urban["cols"][both][hot],
                               feat_names).mean(axis=0)

print(f"  Mean LST of SUHIs  : {lst_hot:.2f} °C  |  "
      f"base + Σ mean SHAP = {pred_hot:.2f} °C")

order_hot = np.argsort(mean_shap_hot)[::-1]
_signed_bar(mean_shap_hot, feat_mean_hot, labels_short, order_hot,
            f"SHAP — all urban heat islands (SUHII > {SUHII_K:g})\n"
            f"n = {n_hot:,} px | mean LST = {lst_hot:.2f} °C",
            OUT_DIR / "shap_all_suhis.png",
            ylim=(len(order_hot) - 0.5, -0.5))

_waterfall(mean_shap_hot, labels_short, order_hot, urban["base_value"], pred_hot,
           f"SHAP waterfall — average urban heat island (SUHII > {SUHII_K:g})\n"
           "base value + Σ mean SHAP = mean predicted LST",
           OUT_DIR / "shap_all_suhis_waterfall.png",
           ylim=(len(order_hot) + 0.3, -0.7))

print(f"\n  {'feature':<20s}{'mean SHAP':>12s}{'mean value':>13s}")
for i in order_hot:
    print(f"  {feat_names[i]:<20s}{mean_shap_hot[i]:>+12.3f}"
          f"{feat_mean_hot[i]:>13.3f}")

del sv_both, lst_both, urban
gc.collect()


# =============================================================================
#%% 9) SUMMARY
# =============================================================================

print("\n" + "="*65)
print(f"SUMMARY — 07b_shap_figures.py ({MODEL_NAME})")
print("="*65)
written = sorted(p.name for p in OUT_DIR.glob(f"*{MODEL_NAME}*")
                 if p.suffix in (".png", ".csv"))
written += ["shap_all_suhis.png", "shap_all_suhis_waterfall.png"]
for name in written:
    print(f"  {name}")
print(f"\n  Exported to : {OUT_DIR}")
print("  Next step   : 07c_shap_vif.py (redundancy in the SHAP space)")
print("="*65 + "\n")
