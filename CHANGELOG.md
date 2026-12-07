# Changelog

## v2.1.0 — 2026-12-08 (supplementary figures)

### Added
- `supplementary/figures/` — Supplementary Figs. S1–S5 (formerly appendix Figs. A.1–A.5 of the manuscript),
  with their captions in `supplementary/figures/README.md`: continuous SUHII (S1), robustness of the CHVI
  class ranking (S2), LST and CHVI with DHS cluster locations (S3), building height and built-area
  probability (S4), CHVI buffer sensitivity (S5).

### Changed
- Figure references in `README.md` follow the new numbering (Fig. A.x → Fig. Sx). Code and results are
  unchanged from v2.0.0.

## v2.0.0 — 2026-12-06 (LCZ maps v3; manuscript FINAL_v11 and thesis FINAL_v4)

### Added
- `gee/lcz_v3_classification.js` — Earth Engine classification actually used for the maps: Landsat 8–9 C2 L2
  annual, dry- and wet-season medians, 10th/90th percentiles, GLCM texture, 60/150 m focal statistics; random
  forest (300 trees, seed 42) with balanced training (≤ 700 pixels per class); 16 classes incl. LCZ 7_F.
- `gee/ghsl_height_by_lcz_v3.js` — GHS-BUILT-H mean building height by v3 class (2018).
- `data/lcz_sites/` — interpreted training/validation sites for 2014 (236), 2018 (368) and 2024 (326), the
  76 held-out validation neighbourhoods and the common 30 m valid mask.
- `scripts/13_lcz_v3_postprocess_accuracy.py` — common grid, majority filter r = 5, boundary cleaning;
  cell- and site-level OA, κ, OA_urban, built/natural OA, OA with LCZ 3 and 3₇ merged; PA/UA/F1; confusion
  matrices; class areas; filter-radius table (Table A.15).
- `scripts/14_lcz_v3_downstream.py` — LST/SUHII by LCZ (Tables 2–3), subclass statistics (Table A.12),
  areas and transition matrices (Fig. 10), ΔLST by trajectory (Table A.13), fate of LCZ 7_F, CHVI by LCZ
  with bootstrap CIs, Q3 concentration-index decomposition, individual and grouped (Table A.16), CHVI OLS.
- `scripts/15_chvi_cluster_lcz_v3.py` — v3 class of each DHS cluster at 250–2,000 m (input of 06–08).
- `scripts/16_mgwr_by_lcz_v3.py` — MGWR local results by v3 class (Tables A.8–A.10).
- `scripts/03c_xgboost_shap_LCZv3.py` — class-specific XGBoost–SHAP models on the v3 classes.
- `scripts/figures/fig07_lcz_maps_v3.py` — Fig. 7.
- `results/lcz_v3/`, `results/tables_v3/`, `results/figures_v3/` — maps, tables and figures of the
  manuscript; each was regenerated from the scripts and matches the reported values.

### Changed
- Fig. 12 / A.1: the LCZ D reference medians are computed from the v3 maps at run time.
- Fig. 16, A.2, A.5: LCZ 7_F (and LCZ 5₆) labels and colours.
- `requirements.txt`: adds pyproj and pillow.
- `.gitignore`: DHS cluster tables and DHS recodes are never committed.

### Moved to legacy
- `scripts/03_xgboost_shap_spatial.py`, `10_lcz_common_grid_filter_transitions.py` and
  `12_lst_suhii_by_lcz_and_trajectories.py` (v1 maps) → `scripts/legacy/`; an unused local random-forest
  variant → `scripts/legacy/13_lcz_v2_local_rf_unused.py`.
- v1 LCZ maps and the v1.0.4 tables → `results/legacy_v1.0.4/`.

## v1.0.4 — 2026-12-04 (final manuscript and thesis)

### Added
- `scripts/12_lst_suhii_by_lcz_and_trajectories.py` — LST and SUHII by class on the final LCZ maps
  (Tables 2–3; all valid 30 m pixels for 2014 and 2024, the 65,535 sample points for 2018), hybrid
  subclass statistics (Table A.12) and ΔLST by mapped trajectory with Kruskal–Wallis (Table A.13,
  Fig. 10a).
- `scripts/figures/` — Fig. 4 (CHVI framework), Fig. 12 / A.1 (SUHII maps), Fig. 16 and Fig. A.3c–d.
- `results/revision_2026-12/Table2_3_LST_SUHII_final_LCZ.csv`, `TableA12_final_LCZ.csv`,
  `TableA13_final_LCZ.csv`.

### Fixed
- Tables 2–3 and A.12 previously came from an earlier, unfiltered classification; they now use the
  final LCZ maps (LCZ D reference: 33.48, 45.46 and 37.32 °C).
- Table A.13 included 952 sample points with missing LST (value 0); they are now excluded
  (N = 64,583; Kruskal–Wallis H = 3484.10).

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
