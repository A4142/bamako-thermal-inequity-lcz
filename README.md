# bamako-thermal-inequity-lcz

Python pipeline for the multi-date analysis of Local Climate Zones (LCZ), land surface
temperature (LST) and DHS-based socio-economic vulnerability in Bamako, Mali
(2014, 2018, 2024): LCZ post-processing and transitions, Landsat–MODIS LST comparison,
MGWR, XGBoost–SHAP, and the Composite Heat Vulnerability Index (CHVI).

Companion code of: Konate, A., Zhou, X. *Spatiotemporal evolution of thermal inequity and informal
settlements in expanding West African cities: an empirical study of Bamako, Mali*
(manuscript under review, *Urban Climate*).

## Repository structure

```
scripts/                       analysis scripts, numbered in run order
  01_chvi_workflow.py          DHS indicators, buffer extraction, SVI / TSI / CHVI at clusters
  02_landsat_modis_validation.py   Landsat vs MODIS LST comparison (Fig. 8)
  03_xgboost_shap_spatial.py   XGBoost–SHAP (original version)
  03b_xgboost_shap_validated.py    validated XGBoost–SHAP: random and spatial-block CV (Fig. 14, Table A.6)
  04_mgwr_pipeline_moran_fixed.py  MGWR with corrected residual Moran's I (Fig. 13, Tables A.8–A.10)
  05_lcz_trajectory_drivers.py LCZ trajectory drivers (original version; Table A.13 now from script 12)
  06_chvi_500m_bootstrap_buffer_sensitivity.py  CHVI by LCZ: bootstrap CIs, weights, buffers (Table A.7)
  07_fig_A2_chvi_robustness.py     Fig. A.2
  08_fig_A5_buffer_sensitivity.py  Fig. A.5
  09_fig15_correlations_500m.py    Fig. 15
  10_lcz_common_grid_filter_transitions.py  common grid, majority filter, boundary cleaning,
                               class areas and full-raster transition matrices (Fig. 10b–d, Tables A.5, A.15)
  11_svi_tsi_chvi_surfaces.py  interpolated SVI / TSI / CHVI GeoTIFFs (Fig. 16, Fig. A.3c–d)
  12_lst_suhii_by_lcz_and_trajectories.py  LST and SUHII by final LCZ (Tables 2–3), hybrid subclasses
                               (Table A.12), ΔLST by trajectory and Kruskal–Wallis (Table A.13, Fig. 10a)
  figures/                     map and diagram scripts: Fig. 4, Fig. 12 / A.1 (SUHII), Fig. 16, Fig. A.3c–d
  legacy/                      superseded versions kept for traceability
results/
  revision_2026-12/            derived tables cited in the manuscript
  rasters/                     final LCZ maps and SVI / TSI / CHVI surfaces (GeoTIFF, EPSG:32629)
data/                          place input data here (not distributed, see below)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

Input paths are read from two environment variables (defaults in brackets):
`BAMAKO_DATA` — input data folder [`data/`]; `BAMAKO_OUT` — output folder [`outputs/`].
Scripts 03b, 10, 11 and 12 take their paths as command-line arguments (see each file header):

```bash
python scripts/10_lcz_common_grid_filter_transitions.py data/lcz results/lcz
python scripts/11_svi_tsi_chvi_surfaces.py data/Cluster_Vulnerability_Results.csv \
       data/Cluster_Vulnerability_Results_2024.csv \
       results/lcz/Bamako_LCZ_2014_final_r5_bclean_commongrid.tif results/rasters
python scripts/12_lst_suhii_by_lcz_and_trajectories.py results/rasters data/lst data/Rands.xls \
       results/revision_2026-12
```

Scripts 06–09 are run from the folder that holds the two DHS cluster tables.

## Index definitions

Cluster level, 500 m buffers, min–max rescaling across the clusters of one year (`_norm`):

* SVI  = [(1 − Wealth_norm) + Age_norm + Housing_norm] / 3   (Eq. 1; wealth enters as deprivation)
* TSI  = minmax(LST_norm + NDBI_norm − NDVI_norm)              (Eq. 3)
* CHVI = (SVI + TSI) / 2                                       (Eq. 4)

Interpolated surfaces (script 11, `results/rasters/`) are display aids only. Cubic
interpolation is not range-preserving; values beyond the cluster range are interpolation
overshoot, and cells outside the clusters' convex hull are nearest-neighbour extrapolation
(`Extrapolation_mask_YYYY.tif`). All reported statistics use the cluster-level values.

## LCZ post-processing (script 10)

Unfiltered random-forest maps → one 30 m grid (2014 grid; 2024 resampled by nearest
neighbour) → common valid mask (904,001 cells, 812.17 km²) → circular focal-majority filter
(radius 5 cells) → one-cell two-way boundary cleaning → class areas and full-raster
cross-tabulation. Row and column totals of every transition matrix equal the class areas.

## Data availability

* Landsat 8–9 Collection 2, MODIS MOD11A1, WorldPop, VIIRS, TerraClimate, SRTM, HydroRIVERS,
  GHS-BUILT-H and Dynamic World are public (see the manuscript, Table 1).
* DHS household records and DHS cluster coordinates are **not redistributed** (DHS Program
  terms of use); request them at https://dhsprogram.com. Scripts 01, 06–09 and 11 need them.

## Citation

See `CITATION.cff`. Archived on Zenodo (each release has its own DOI).

## License

MIT
