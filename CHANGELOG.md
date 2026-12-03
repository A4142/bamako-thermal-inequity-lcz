# Changelog

## v1.0.3 — 2026-12-03 (manuscript revision, reviewer points 3–4)

### Added
- `scripts/10_lcz_common_grid_filter_transitions.py` — one 30 m grid and common valid mask for
  2014/2018/2024, circular majority filter (r = 3/5/7), boundary cleaning, class areas for each
  stage and full-raster transition matrices (cell counts, km², row %); totals reproduce the class
  areas (Fig. 10b–d, Tables A.5, A.15). Final LCZ GeoTIFFs carry the WUDAPT colour table.
- `scripts/11_svi_tsi_chvi_surfaces.py` — SVI, TSI and CHVI recomputed from Eqs. 1, 3, 4 and
  checked against the cluster tables; interpolated GeoTIFFs (100 m, EPSG:32629), classified CHVI,
  extrapolation masks and a table of overshoot and extrapolation shares (Fig. 16, Fig. A.3c–d).
- `scripts/06`–`09` — CHVI 500 m bootstrap/weight/buffer sensitivity and Figs A.2, A.5, 15
  (previously distributed outside the repository).
- `results/rasters/` — final LCZ maps and SVI/TSI/CHVI surfaces for 2018 and 2024.
- `results/revision_2026-12/LCZ_areas_transitions_reconciled.xlsx`.
- `.zenodo.json`; full `README.md` (structure, run order, index definitions, data availability).

### Changed
- Scripts moved out of the nested `scripts/scripts/...` folders into `scripts/`; numbering made
  unique; `04_mgwr_pipeline.py` moved to `scripts/legacy/`.
- Hard-coded Windows paths replaced by the `BAMAKO_DATA` / `BAMAKO_OUT` environment variables.

### Fixed
- Earlier SVI/CHVI GeoTIFF exports had their rows in reverse (north–south) order relative to their
  georeferencing; surfaces are now written north-up from the cluster coordinates.

### Removed
- `results/revision_2026-12/LCZ_filter_radius_effects.xlsx` (superseded by the reconciled workbook).

## v1.0.2 — 2026-12-03 (manuscript revision)

### Added
- `scripts/03b_xgboost_shap_validated.py` — validates every model whose SHAP values are
  interpreted (global annual model and class-specific models), with random 5-fold and
  KMeans spatial-block cross-validation, a training-fold-mean baseline, fold-level export
  and exact TreeSHAP (`pred_contribs`). Usage: `python 03b_xgboost_shap_validated.py <Rands.xls> <output_dir>`.
- `scripts/04_mgwr_pipeline_moran_fixed.py` — MGWR pipeline with a corrected residual
  Moran's I (libpysal KNN weights, k = 8, row-standardized, 999 permutations; k = 4 and 16
  as sensitivity). The header documents the bandwidth-search behaviour of `mgwr`.
- `results/revision_2026-12/` — derived outputs cited in the manuscript:
  - `LCZ_filter_radius_effects.xlsx` — class areas of the unfiltered random-forest maps and
    after 3/5/7-pixel-radius majority filters (2014, 2018, 2024);
  - `MGWR_residual_Moran_results.csv` — residual Moran's I by year and k;
  - `XGBoost_validation_revised.xlsx` — model summaries, fold-level results, aggregation
    rules, mean |SHAP| and configuration;
  - `CHVI_LCZ_bootstrap_weights_2018.xlsx`, `CHVI_LCZ_bootstrap_weights_2024.xlsx` —
    LCZ-level bootstrap 95% CIs of mean CHVI and weight-sensitivity ranks.
- `libpysal`, `esda` added to `requirements.txt`.

### Data not redistributed
DHS household records and DHS cluster GPS coordinates are not included (DHS Program terms
of use). They can be requested from https://dhsprogram.com after registration.
