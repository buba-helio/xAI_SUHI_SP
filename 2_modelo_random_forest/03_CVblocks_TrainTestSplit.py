# -*- coding: utf-8 -*-
"""
02_Cross_validation_blocks.py — TCC UHI São Paulo
==============================================
Step-by-step pipeline:
  0) Load rasters + boundary
  1) EDA — boxplots for all variables (SP pixels only)
  2) Build spatial block grid with buffer zones
  3) Visualise block classification + train/test split
  4) 5-fold spatial CV with buffer exclusion
  5) Train Random Forest — global + hotspot performance
  6) Save outputs for next scripts

Outputs → outputs/2_modelo_random_forest/{candidate}/
  rf_model.pkl
  pixel_arrays.pkl
  boxplots.png
  block_classification.png
  train_test_split.png
  cv_folds.png
  performance_global_vs_hotspot.png
  candidate_comparison.csv

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""

import sys
import gc
import pickle
import time
from pathlib import Path

# ── Allow imports from project root ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Rectangle, Patch
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.features import rasterize as _rasterize
from scipy.ndimage import binary_dilation
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union
from shapely.prepared import prep
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    RASTER_FILES, TARGET, BOUNDARY_PATH, OUTPUT_DIR,LABELS_PT,
    RESAMPLING_METHODS, SEED
)

np.random.seed(SEED)

#%%CANDIDATE FEATURE SETS — edit here to change model specification

CANDIDATES = {
    "Control_14": [
        "DEM", "Slope", "CosAspect",
        "NDVI", "NDBI", "MNDWI", "NDMI",
        "Albedo", "Emissivity",
        "LST_Range", "NDVI_spatial_std",
        "GHSL_population", "GHSL_BuiltUpVolume", "Imperviousness",
    ],
    "Actionable_11": [
        "NDVI", "NDBI", "NDMI", "MNDWI",
        "Albedo", "Emissivity",
        "Imperviousness", "GHSL_BuiltUpVolume", "GHSL_population",
        "LST_Range", "NDVI_spatial_std",
    ],
    "Actionable_8": [
        "NDVI", "Albedo", "Imperviousness",
        "GHSL_BuiltUpVolume", "GHSL_population",
        "LST_Range", "NDVI_spatial_std", "Emissivity",
    ],
}

OUT_DIR = OUTPUT_DIR / "2_modelo_random_forest"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 150


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def save_and_show(path, dpi=DPI, bbox_inches=None):
    plt.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.show()
    plt.close()


def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd


def compute_metrics(y_true, y_pred):
    return {
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
    }


#%% STEP 0 — LOAD RASTERS + BOUNDARY

# ── All feature names across all candidates (union) ───────────────────────
all_features_needed = sorted(
    set(f for feats in CANDIDATES.values() for f in feats)
)
print(f"Features needed across all candidates: {all_features_needed}")

# ── Load LST first to establish reference grid ────────────────────────────
rasters, nodata_map = {}, {}
with rasterio.open(RASTER_FILES[TARGET]) as src:
    ref_transform = src.transform
    ref_crs       = src.crs
    ref_shape     = (src.height, src.width)
    rasters[TARGET]    = src.read(1).astype("float32")
    nodata_map[TARGET] = src.nodata
    meta               = src.meta.copy()
    bounds             = src.bounds

print(f"\nReference grid (LST):")
print(f"  Shape     : {ref_shape}")
print(f"  CRS       : {ref_crs}")
print(f"  Transform : {ref_transform}")

# ── Load all other rasters, warping to LST grid if needed ─────────────────
for name in all_features_needed:
    with rasterio.open(RASTER_FILES[name]) as src:
        aligned = (src.crs == ref_crs and
                   src.transform == ref_transform and
                   src.shape == ref_shape)
        if aligned:
            rasters[name]    = src.read(1).astype("float32")
            nodata_map[name] = src.nodata
            print(f"  {name:<22} aligned ✓")
        else:
            vrt_opts = dict(
                crs=ref_crs, transform=ref_transform,
                width=ref_shape[1], height=ref_shape[0],
                resampling=RESAMPLING_METHODS.get(name)
            )
            with WarpedVRT(src, **vrt_opts) as vrt:
                rasters[name]    = vrt.read(1).astype("float32")
                nodata_map[name] = src.nodata
            print(f"  {name:<22} resampled ✓  ({src.width}×{src.height} → "
                  f"{ref_shape[1]}×{ref_shape[0]})")

pixel_size_m  = abs(meta["transform"].a)
height, width = ref_shape
print(f"\nPixel size: {pixel_size_m:.2f} m")

# ── Load SP boundary + build mask ─────────────────────────────────────────
boundary = gpd.read_file(BOUNDARY_PATH, encoding="latin1")
if boundary.crs != ref_crs:
    boundary = boundary.to_crs(ref_crs)

boundary_union = unary_union(boundary.geometry)
boundary_prep  = prep(boundary_union)

sp_mask = _rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=ref_shape, transform=ref_transform,
    fill=0, dtype="uint8", all_touched=False
).astype(bool)
print(f"SP mask: {sp_mask.sum():,} pixels ({sp_mask.mean()*100:.1f}% of raster)")


#%%  STEP 1 — SPATIAL BLOCK GRID + BUFFER ZONES

print("\n" + "="*65)
print("STEP 1 — Construção da grade de blocos espaciais com buffer")
print("="*65)

BLOCK_SIZE_M  = 3000   # block side in metres
BUFFER_SIZE_M = 900   # exclusion buffer in metres

block_size_px = int(BLOCK_SIZE_M / pixel_size_m)
buffer_px     = int(np.ceil(BUFFER_SIZE_M / pixel_size_m))
n_blocks_row  = int(np.ceil(height / block_size_px))
n_blocks_col  = int(np.ceil(width  / block_size_px))

print(f"Block size : {BLOCK_SIZE_M} m = {block_size_px} px")
print(f"Buffer     : {BUFFER_SIZE_M} m = {buffer_px} px")
print(f"Grid       : {n_blocks_row} × {n_blocks_col} blocks")

blocks = []
for br in range(n_blocks_row):
    for bc in range(n_blocks_col):
        x_min = bounds.left + bc * block_size_px * pixel_size_m
        x_max = bounds.left + (bc + 1) * block_size_px * pixel_size_m
        y_max = bounds.top  - br * block_size_px * pixel_size_m
        y_min = bounds.top  - (br + 1) * block_size_px * pixel_size_m
        geom  = shapely_box(x_min, y_min, x_max, y_max)

        inside  = boundary_prep.contains(geom)
        inter   = boundary_prep.intersects(geom)
        partial = inter and (not inside)
        outside = not inter

        blocks.append((br, bc, geom, inside, partial, outside))

blocks_gdf = gpd.GeoDataFrame(
    blocks,
    columns=["block_r", "block_c", "geometry", "inside", "partial", "outside"],
    crs=ref_crs
)

inside_blocks = set(zip(
    blocks_gdf.loc[blocks_gdf["inside"], "block_r"].astype(int),
    blocks_gdf.loc[blocks_gdf["inside"], "block_c"].astype(int)
))
partial_blocks = set(zip(
    blocks_gdf.loc[blocks_gdf["partial"], "block_r"].astype(int),
    blocks_gdf.loc[blocks_gdf["partial"], "block_c"].astype(int)
))

print(f"Inside blocks: {len(inside_blocks)} | "
      f"Partial: {len(partial_blocks)} | "
      f"Outside: {len(blocks) - len(inside_blocks) - len(partial_blocks)}")


#%% # STEP 2 — VISUALISE BLOCK CLASSIFICATION + TRAIN/TEST SPLIT

print("\n" + "="*65)
print("STEP 2 -Separação treino/teste por blocos espaciais")
print("="*65)

_bx  = boundary.total_bounds
_pad = (_bx[2] - _bx[0]) * 0.06

# ── Mapa único: classificação + split treino/teste ────────────────────────
inside_blocks_list = sorted(list(inside_blocks))
train_blocks_list, test_blocks_list = train_test_split(
    inside_blocks_list, test_size=0.2, random_state=SEED
)
train_blocks_set = set(train_blocks_list)
test_blocks_set  = set(test_blocks_list)

fig, ax = plt.subplots(figsize=(12, 12))
for _, row in blocks_gdf.iterrows():
    key  = (int(row["block_r"]), int(row["block_c"]))
    minx, miny, maxx, maxy = row.geometry.bounds
    if row["outside"]:
        continue
    elif row["partial"]:
        fc, al = "lightgray", 0.35
    elif key in train_blocks_set:
        fc, al = "lightblue", 0.65
    elif key in test_blocks_set:
        fc, al = "coral", 0.75
    else:
        fc, al = "lightgray", 0.25
    ax.add_patch(Rectangle((minx, miny), maxx-minx, maxy-miny,
                            facecolor=fc, edgecolor="gray", alpha=al, linewidth=0.4))

boundary.plot(ax=ax, facecolor="none", edgecolor="red", linewidth=2.5, zorder=10)
ax.set_xlim(_bx[0]-_pad, _bx[2]+_pad)
ax.set_ylim(_bx[1]-_pad, _bx[3]+_pad)
ax.legend(handles=[
    Patch(facecolor="lightblue", alpha=0.65, edgecolor="gray",
          label=f"Treino ({len(train_blocks_list)} blocos)"),
    Patch(facecolor="coral",     alpha=0.75, edgecolor="gray",
          label=f"Teste ({len(test_blocks_list)} blocos)"),
    Patch(facecolor="lightgray", alpha=0.35, edgecolor="gray",
          label="Blocos parcialmente\nfora de SP (excluídos)"),
    mlines.Line2D([], [], color="red", linewidth=2.5,
                  label="Limite do município\nde São Paulo"),
], loc="upper right", fontsize=9, handlelength=1.5,
   borderpad=0.6, labelspacing=0.5, handletextpad=0.5)
ax.set_title(
    f"Separação espacial treino/teste — blocos de {BLOCK_SIZE_M} m (80/20)",
    fontweight="bold"
)
ax.grid(True, alpha=0.2)
plt.tight_layout()
save_and_show(OUT_DIR / "train_test_split.png")


#%% STEP 3 — 5-FOLD SPATIAL CV WITH BUFFER EXCLUSION

print("\n" + "="*65)
print("STEP 3 — Validação cruzada espacial com zona de exclusão")
print("="*65)

N_FOLDS = 5

def get_fold_splits(all_features, sp_mask, rasters, nodata_map):
    """Build X, y, coords for inside-block pixels only."""
    valid_mask = np.ones(rasters[TARGET].shape, dtype=bool)
    for name, arr in rasters.items():
        valid_mask &= ~np.isnan(arr)
        valid_mask &= ~_is_nodata(arr, nodata_map.get(name))
    master_mask = valid_mask & sp_mask

    rows_px, cols_px = np.where(master_mask)
    block_r_px = rows_px // block_size_px
    block_c_px = cols_px // block_size_px
    in_inside   = np.array(
        [(int(r), int(c)) in inside_blocks
         for r, c in zip(block_r_px, block_c_px)], dtype=bool
    )
    rows_px = rows_px[in_inside]
    cols_px = cols_px[in_inside]

    X_all      = np.column_stack([rasters[n][rows_px, cols_px]
                                   for n in all_features]).astype("float32")
    y_all      = rasters[TARGET][rows_px, cols_px].astype("float32")
    coords_all = np.column_stack([rows_px, cols_px]).astype("int32")
    return X_all, y_all, coords_all


print("Construindo divisões de fold...")
_feat_union = all_features_needed
X_fold_base, y_fold_base, coords_fold_base = get_fold_splits(
    _feat_union, sp_mask, rasters, nodata_map
)

br_base = coords_fold_base[:, 0] // block_size_px
bc_base = coords_fold_base[:, 1] // block_size_px

in_train          = np.array(
    [(int(r), int(c)) in train_blocks_set for r, c in zip(br_base, bc_base)],
    dtype=bool
)
coords_train_base = coords_fold_base[in_train]
br_tr             = coords_train_base[:, 0] // block_size_px
bc_tr             = coords_train_base[:, 1] // block_size_px
train_blocks_unique = np.unique(np.column_stack([br_tr, bc_tr]), axis=0)

r0 = coords_train_base[:, 0].min()
c0 = coords_train_base[:, 1].min()
H  = int(coords_train_base[:, 0].max() - r0 + 1)
W  = int(coords_train_base[:, 1].max() - c0 + 1)

kf        = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_data = {}

for fold, (_, val_block_idx) in enumerate(kf.split(train_blocks_unique), start=1):
    val_blocks_set_fold = set(map(tuple, train_blocks_unique[val_block_idx]))
    val_mask = np.array(
        [(int(r), int(c)) in val_blocks_set_fold for r, c in zip(br_tr, bc_tr)],
        dtype=bool
    )
    val_idx = np.where(val_mask)[0]

    r_loc = (coords_train_base[:, 0] - r0).astype(int)
    c_loc = (coords_train_base[:, 1] - c0).astype(int)

    val_grid = np.zeros((H, W), dtype=bool)
    val_grid[r_loc[val_idx], c_loc[val_idx]] = True

    # ── Chebyshev buffer: elemento estruturante quadrado ─────────────────
    struct   = np.ones((2*buffer_px+1, 2*buffer_px+1), dtype=bool)
    buf_grid = binary_dilation(val_grid, structure=struct)

    in_buffer   = buf_grid[r_loc, c_loc]
    buffer_only = in_buffer & ~val_mask
    train_fold  = ~val_mask & ~in_buffer

    # Contorno visual com cantos retos (Chebyshev = mitre join)
    val_geoms = [
        row.geometry for _, row in blocks_gdf.iterrows()
        if (int(row["block_r"]), int(row["block_c"])) in val_blocks_set_fold
    ]
    buffer_outline = (
        unary_union(val_geoms).buffer(
            BUFFER_SIZE_M,
            cap_style=3,        # cantos quadrados
            join_style=2,       # junções em mitra (sem arredondamento)
            mitre_limit=BUFFER_SIZE_M * 100
        ) if val_geoms else None
    )

    n_train  = int(train_fold.sum())
    n_buf    = int(buffer_only.sum())
    n_val    = int(val_mask.sum())
    n_total  = n_train + n_buf + n_val

    fold_data[fold] = {
        "val_blocks_set":    val_blocks_set_fold,
        "train_blocks_used": set(zip(br_tr[train_fold], bc_tr[train_fold])),
        "n_train":           n_train,
        "n_buffer":          n_buf,
        "n_val":             n_val,
        "n_total":           n_total,
        "buffer_outline":    buffer_outline,
    }
    print(f"  Fold {fold} | treino={n_train:,} ({n_train/n_total*100:.1f}%)  "
          f"buffer={n_buf:,} ({n_buf/n_total*100:.1f}%)  "
          f"val={n_val:,} ({n_val/n_total*100:.1f}%)")

del X_fold_base, y_fold_base, coords_fold_base, coords_train_base
gc.collect()

#%% ─ Mapa dos 5 folds em linha horizontal ─────────────────────────────────
COL = {
    "train":  ("lightblue", 0.65),
    "val":    ("orange",    0.75),
    "test":   ("crimson",   0.75),
    "out":    ("lightgray", 0.15),
    "buffer": ("lightgray", 0.25),
}

fig, axes = plt.subplots(1, N_FOLDS, figsize=(9.72, 4), constrained_layout=True)

for fold, fd in fold_data.items():
    ax = axes[fold - 1]

    for _, row in blocks_gdf.iterrows():
        minx, miny, maxx, maxy = row.geometry.bounds
        key = (int(row["block_r"]), int(row["block_c"]))
        if row["outside"]:
            fc, al = COL["out"]
        elif key in test_blocks_set:
            fc, al = COL["test"]
        elif key in fd["val_blocks_set"]:
            fc, al = COL["val"]
        elif key in fd["train_blocks_used"]:
            fc, al = COL["train"]
        else:
            fc, al = COL["buffer"]
        ax.add_patch(Rectangle((minx, miny), maxx-minx, maxy-miny,
                                facecolor=fc, edgecolor="gray",
                                alpha=al, linewidth=0.3))

    if fd["buffer_outline"] is not None:
        gpd.GeoSeries([fd["buffer_outline"]]).plot(
            ax=ax, facecolor="none", edgecolor="darkgoldenrod",
            linewidth=1.2, linestyle="-.", zorder=11
        )

    boundary.plot(ax=ax, facecolor="none", edgecolor="red",
                  linewidth=1.5, zorder=12)

    ax.set_xlim(_bx[0]-_pad, _bx[2]+_pad)
    ax.set_ylim(_bx[1]-_pad, _bx[3]+_pad)
    ax.set_xticks([]); ax.set_yticks([])

    n_tr  = fd["n_train"];  n_bu = fd["n_buffer"]
    n_va  = fd["n_val"];    n_to = fd["n_total"]
    ax.set_title(f"Fold {fold}", fontweight="bold", fontsize=9)
    ax.text(
        0.02, -0.02,
        f"Treino:  {n_tr:,} px ({n_tr/n_to*100:.1f}%)\n"
        f"Buffer:  {n_bu:,} px ({n_bu/n_to*100:.1f}%)\n"
        f"Val:     {n_va:,} px ({n_va/n_to*100:.1f}%)",
        transform=ax.transAxes,
        fontsize=7.5,
        verticalalignment="top",
        horizontalalignment="left",
        fontfamily="monospace"
    )

# Legenda global abaixo dos mapas
fig.legend(handles=[
    Patch(facecolor=COL["train"][0], alpha=COL["train"][1],
          edgecolor="gray", label="Treino (este fold)"),
    Patch(facecolor=COL["val"][0],   alpha=COL["val"][1],
          edgecolor="gray", label="Validação (este fold)"),
    Patch(facecolor=COL["test"][0],  alpha=COL["test"][1],
          edgecolor="gray", label="Teste holdout (fixo)"),
    mlines.Line2D([], [], color="darkgoldenrod", linewidth=1.5,
                  linestyle="-.",
                  label=f"Zona de exclusão ({BUFFER_SIZE_M} m, Chebyshev)"),
    mlines.Line2D([], [], color="red", linewidth=2,
                  label="Município de São Paulo"),
], loc="lower center", ncol=5, fontsize=7.5, frameon=True,
   bbox_to_anchor=(0.5, -0.05))

plt.suptitle(
    f"Validação cruzada espacial — {N_FOLDS} folds com buffer de exclusão de {BUFFER_SIZE_M} m",
    fontweight="bold", fontsize=11, y=0.96
)
save_and_show(OUT_DIR / "cv_folds.png", bbox_inches="tight")

#%% CHECKPOINT — salvar estado após Step 3
# Permite rodar 03_shap_global.py em sessão separada sem reprocessar

import pickle

checkpoint = {
    # Rasters e metadados
    "rasters":          rasters,
    "nodata_map":       nodata_map,
    "meta":             meta,
    "bounds":           bounds,
    "pixel_size_m":     pixel_size_m,
    "height":           height,
    "width":            width,
    "ref_crs":          ref_crs,
    "ref_transform":    ref_transform,
    # Máscara SP
    "sp_mask":          sp_mask,
    # Blocos
    "blocks_gdf":       blocks_gdf,
    "inside_blocks":    inside_blocks,
    "partial_blocks":   partial_blocks,
    "block_size_px":    block_size_px,
    "buffer_px":        buffer_px,
    # Splits treino/teste
    "train_blocks_set": train_blocks_set,
    "test_blocks_set":  test_blocks_set,
    "train_blocks_list":train_blocks_list,
    "test_blocks_list": test_blocks_list,
    # Candidatos
    "CANDIDATES":       CANDIDATES,
    "all_features_needed": all_features_needed,
    # Parâmetros
    "BLOCK_SIZE_M":     BLOCK_SIZE_M,
    "BUFFER_SIZE_M":    BUFFER_SIZE_M,
    "fold_data": {
        fold: {
            "val_blocks_set":    fd["val_blocks_set"],
            "train_blocks_used": fd["train_blocks_used"],
            "n_train":           fd["n_train"],
            "n_buffer":          fd["n_buffer"],
            "n_val":             fd["n_val"],
            }
        for fold, fd in fold_data.items()
    },
}

checkpoint_path = OUT_DIR / "checkpoint_step3.pkl"
with open(checkpoint_path, "wb") as f:
    pickle.dump(checkpoint, f)
print(f"\nCheckpoint salvo: {checkpoint_path}")
print("Para continuar em outra sessão, rode 03_shap_global.py diretamente.")