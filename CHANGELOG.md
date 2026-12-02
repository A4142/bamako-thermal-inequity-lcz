# Changelog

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
