# xAI and Surface Urban Heat Islands in São Paulo

Explainable-AI pipeline for land surface temperature (LST) in São Paulo. A Random
Forest regresses LST from nine environmental predictors on a common 30 m grid;
SHAP then attributes every urban pixel's predicted temperature to those predictors,
grouping them into physical dimensions, and the result is aggregated to census
sectors to prioritise intervention areas against social vulnerability.

Everything is driven by [`config.py`](config.py) — paths, predictors, model identity
and labels live there, so changing a raster or a parameter propagates to every stage.

## Pipeline

| Stage | Script | What it produces |
|---|---|---|
| 0 — preprocessing | `00_census_vulnerability.py` | Census-sector vulnerability tables from IBGE 2022 (`data/SP_sectors_vulnerability.*`) |
| | `01_preflight_check.py` | Raster grid/CRS/NoData checks |
| | `02_boxplots.py` | Predictor distributions |
| | `02b_variogram_analysis.py` | Spatial autocorrelation ranges |
| | `02c_blockcv_sensitivity.py` | Spatial block size for cross-validation |
| 1 — UHI identification | `03_urban_rural_lst.py` | Urban/rural LST statistics, LST σ-bands |
| | `03a_priority.py` | Priority map from SUHI intensity |
| 2 — Random Forest | `04_CVblocks_TrainTestSplit.py` | Spatially blocked CV train/test splits |
| | `05_rf_hyperparameter_tuning.py` (+ `05b`, `05c`) | Hyperparameter search, baselines, tree-count sweep |
| | `06_rf_final_model.py` | Final model (`rf_model.pkl`) and the raster checkpoint |
| | `06c_vif_analysis.py` | Predictor collinearity (VIF) |
| 3 — SHAP | `07_shap_field.py` | Per-pixel SHAP field → `shap_full_{scope}_{model}.npz` |
| | `07b_shap_figures.py` | Beeswarm, bar and trend figures (reads the npz, no re-explaining) |
| | `07c_shap_vif.py` | Collinearity in SHAP space |
| | `08_SHAP_group_analysis.py` | Physical-dimension aggregation (morphology, surface, green cover, topography) |
| | `08b`–`08d` | What-if scenarios (green canopy, urban morphology, height cap) |
| 4 — risk | `09_sector_aggregation.py` … `13a_main_driver_priority.py` | Sector aggregation, driver maps, bivariate vulnerability, prioritisation |
| 5 — explorer | `14_shap_explorer.py` | Interactive Streamlit app (map + polygon SHAP aggregation + what-if) |

`_shap_shard_worker.py` is a helper subprocess used by stage 3 to spread the forest
across CPUs as memory-bounded shards.

## Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\pip install -r requirements.txt
# Linux / macOS
.venv/bin/pip install -r requirements.txt
```

Versions are pinned to the reference run. The model artifacts are pickles, so bumping
scikit-learn or numpy requires regenerating them.

## Data (not versioned)

`data/` and `outputs/` are excluded from git — they are large rasters and binary model
artifacts. To run the pipeline, place these in `data/`:

| File | Content |
|---|---|
| `00_SaoPaulo_Median_ST_Summers_2022-2026.tif` | LST — the target and the reference grid |
| `1_SaoPaulo_Median_Albedo_Summers_2022-2026.tif` | Albedo |
| `2_SaoPaulo_GHSL_BuiltUpSurface_Percent_2025.tif` | Built-up surface (GHSL, %) |
| `3_SaoPaulo_GHSL_ANBH_30m_bilinear_2018.tif` | Average net building height |
| `4_SaoPaulo_TreeClassProbability_Median_Summers_2022_2026.tif` | Tree canopy cover probability |
| `5_SaoPaulo_NonTreeVegetationClassProbability_Median_Summers_2022_2026.tif` | Non-tree vegetation cover |
| `6_SaoPaulo_Nasa_DEM.tif` | Elevation |
| `7_SaoPaulo_Slope_from_DEM.tif` | Slope |
| `8_SaoPaulo_Cosine_Aspect_Solar_Corrected.tif` | Cosine of solar-corrected aspect |
| `9_SaoPaulo_Median_MNDWI_Summers_2022-2026.tif` | MNDWI (water mask source) |
| `SaoPaulo_City_Boundary_UTM23S.shp` (+ `.dbf/.shx/.prj/.cpg`) | Municipality boundary |
| `geoportal_pde2014_v_zu_zr_01a_map_v2.geojson` | PDE 2014 zoning (urban-zone mask) |
| `SP_sectors_vulnerability.parquet` / `.gpkg` | Census sectors + vulnerability flags |

The ten rasters must share the LST grid (CRS, transform, shape). Verify with:

```bash
python config.py
```

That self-check reports every missing path and any raster not aligned to the LST grid.

## Interactive explorer

```bash
streamlit run 5_shap_explorer/14_shap_explorer.py
```

The app reads precomputed SHAP fields — it never runs the model for the map — so it
needs `outputs/` from stages 2–4. It draws a polygon on the map and aggregates the SHAP
values of the pixels inside it, then offers a what-if panel driven by the Random Forest.

## SHAP data contract

`np.savez_compressed` with exactly six keys, written by `07_shap_field.py` and read by
every downstream script:

```
shap_vals      (n_pixels, n_features) float  — SHAP values in °C
rows, cols     (n_pixels,) int               — pixel indices on the LST grid
lst            (n_pixels,) float             — observed LST of those pixels
feature_names  (n_features,) str             — must match config.MODEL_PREDICTORS order
base_value     float                         — model expected value
```

Two scopes are produced: `shap_full_municipality_*.npz` and `shap_full_urban_*.npz`
(the urban field is a slice of the municipality field — same pixels, same forest).

`approximate=True` (Saabas) is the default: exact TreeSHAP costs ~4–5 s per pixel for
this 300-tree, depth-44 forest, i.e. thousands of CPU-hours at city scale. Exact values
are drop-in compatible — same six keys, same pixel ordering — so a higher-fidelity run
can replace the npz without touching the app.

## Reproducibility

`config.SEED = 42`; spatial blocking and all random draws use it. The reference model is
`config.MODEL_NAME`, named after the predictor set it was trained on.

## Author

Helio Mubarac — TCC, Universidade de São Paulo.
