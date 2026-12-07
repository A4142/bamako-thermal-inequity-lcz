# bamako-thermal-inequity-lcz

Code, training data and derived results for the multi-date analysis of Local Climate Zones (LCZ),
land surface temperature (LST) and DHS-based heat vulnerability in Bamako, Mali (2014, 2018, 2024):
Earth Engine LCZ classification, map post-processing and accuracy assessment, LST and SUHII by LCZ,
LCZ transitions, Landsat–MODIS LST comparison, MGWR, XGBoost–SHAP, the Composite Heat
Vulnerability Index (CHVI) and the decomposition of thermal inequality (concentration index).

Companion code of: Konate, A., Zhou, X. *Spatiotemporal evolution of thermal inequity and informal
settlements in expanding West African cities: an empirical study of Bamako, Mali*
(manuscript under review, *Urban Climate*), and of the first author's master's thesis
(Wuhan University of Technology).

**Release v2.0.0** uses the LCZ maps v3 (December 2026): 16 classes including the local subclass
LCZ 7_F (lightweight low-rise compounds on exposed soil), balanced training, and validation in
76 held-out neighbourhoods. Results of v1.0.4 are kept in `results/legacy_v1.0.4/`.

## Repository structure

```
gee/
  lcz_v3_classification.js          Earth Engine random-forest LCZ classification (one run per year)
  ghsl_height_by_lcz_v3.js          GHS-BUILT-H mean height by LCZ class (2018)
data/
  lcz_sites/                        interpreted training/validation sites, validation neighbourhoods,
                                    common 30 m valid mask (see data/README.md)
scripts/                            Python, numbered in run order
  01_chvi_workflow.py               DHS indicators, buffer extraction, SVI / TSI / CHVI at clusters
  02_landsat_modis_validation.py    Landsat vs MODIS LST comparison (Fig. 8)
  03b_xgboost_shap_validated.py     validated XGBoost–SHAP: random and spatial-block CV
  03c_xgboost_shap_LCZv3.py         same, class-specific models on the v3 classes (Fig. 14, Table A.6)
  04_mgwr_pipeline_moran_fixed.py   MGWR with residual Moran's I (Fig. 13)
  05_lcz_trajectory_drivers.py      LCZ trajectory drivers (original version)
  06_chvi_500m_bootstrap_buffer_sensitivity.py   CHVI by LCZ: bootstrap CIs, weights, buffers (Table A.7)
  07_fig_A2_chvi_robustness.py      Fig. S2
  08_fig_A5_buffer_sensitivity.py   Fig. S5
  09_fig15_correlations_500m.py     Fig. 15
  11_svi_tsi_chvi_surfaces.py       interpolated SVI / TSI / CHVI GeoTIFFs (Fig. 16, Fig. S3c–d)
  13_lcz_v3_postprocess_accuracy.py common grid, majority filter (r = 5), boundary cleaning, accuracy
                                    (Tables A.1–A.4), class areas (Table A.5), filter effect (Table A.15)
  14_lcz_v3_downstream.py           LST/SUHII by LCZ (Tables 2–3), transitions (Fig. 10), trajectories
                                    (Table A.13), CHVI by LCZ, Q3 concentration-index decomposition (Table A.16)
  15_chvi_cluster_lcz_v3.py         v3 LCZ of each DHS cluster at 250–2,000 m, input of scripts 06–08
  16_mgwr_by_lcz_v3.py              MGWR local results summarised by v3 class (Tables A.8–A.10)
  lcz_filters.py                    majority filter and boundary cleaning used by script 13
  figures/                          Fig. 4, Fig. 7, Fig. 12 / S1 (SUHII), Fig. 16, Fig. S3c–d
  legacy/                           superseded scripts (v1 maps: 03, 10, 12; unused local RF variant)
results/
  lcz_v3/                           final and unfiltered v3 LCZ maps (GeoTIFF, EPSG:32629, 30 m),
                                    raw Earth Engine outputs, accuracy, confusion matrices, class areas
  tables_v3/                        all tables of the manuscript computed on the v3 maps
  figures_v3/                       figures of the manuscript (PNG)
  rasters/                          SVI / TSI / CHVI surfaces 2018 and 2024, extrapolation masks
  legacy_v1.0.4/                    v1 LCZ maps and tables of release v1.0.4
supplementary/
  figures/                          Supplementary Figs. S1–S5 of the manuscript, with captions (README.md)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Workflow (v2.0.0)

1. **Classification (Earth Engine).** Open `gee/lcz_v3_classification.js` in the Code Editor, set `YEAR`,
   paste the content of `data/lcz_sites/S_<YEAR>.json` as `var S = ...;`, run and export `LCZ_<YEAR>_v3`.
   Landsat 8–9 C2 L2 annual, dry-season (Nov–Apr) and wet-season (Jul–Oct) medians, 10th/90th percentiles,
   GLCM texture, 60 m and 150 m focal statistics; random forest (300 trees, seed 42), at most 700
   training pixels per class. The exports used in the paper are in `results/lcz_v3/raw_gee/`.
2. **Post-processing and accuracy.**
   ```bash
   python scripts/13_lcz_v3_postprocess_accuracy.py results/lcz_v3/raw_gee \
          data/lcz_sites/common_valid_mask.tif data/lcz_sites results/lcz_v3
   ```
3. **Analyses on the v3 maps** (inputs not distributed: see `data/README.md`).
   ```bash
   python scripts/14_lcz_v3_downstream.py results/lcz_v3 data data/Rands.xls \
          data/Cluster_Vulnerability_Results.csv data/Cluster_Vulnerability_Results_2024.csv results/tables_v3
   python scripts/15_chvi_cluster_lcz_v3.py results/lcz_v3 data/Cluster_Vulnerability_Results.csv \
          data/Cluster_Vulnerability_Results_2024.csv private_chvi_v3
   cd private_chvi_v3 && python ../scripts/06_chvi_500m_bootstrap_buffer_sensitivity.py \
          && python ../scripts/07_fig_A2_chvi_robustness.py && python ../scripts/08_fig_A5_buffer_sensitivity.py && cd ..
   python scripts/03c_xgboost_shap_LCZv3.py data/Rands.xls results/tables_v3/xgb
   python scripts/16_mgwr_by_lcz_v3.py data results/lcz_v3 results/tables_v3
   ```
4. **Figures.** `BAMAKO_DATA=data BAMAKO_OUT=results/figures_v3 python scripts/figures/fig07_lcz_maps_v3.py`
   (likewise `suhii_maps.py` for Fig. 12 / A.1 and `maps_userstyle.py` for Fig. 16). `BAMAKO_LCZ` and
   `BAMAKO_RASTERS` override the default map folders `results/lcz_v3` and `results/rasters`.

Every table in `results/tables_v3` and `results/lcz_v3` was regenerated with these commands and matches the
values reported in the manuscript.

## LCZ maps v3

Class codes: 1 LCZ 3, 2 LCZ 3₇, 3 LCZ 5, 4 LCZ 5₆, 5 LCZ 6, 6 LCZ 7, 7 LCZ 9, 8 LCZ 10, 9 A, 10 B,
11 C, 12 D, 13 E, 14 F, 15 G, 16 LCZ 7_F; 0 = outside the common grid.

| Final maps | 2014 | 2018 | 2024 |
|---|---|---|---|
| Validation sites (neighbourhoods held out) | 62 | 121 | 80 |
| Overall accuracy, site level (%) | 56.5 | 65.3 | 63.7 |
| Cohen's κ, site level | 0.507 | 0.598 | 0.571 |
| Built / natural agreement, cell level (%) | 91.5 | 95.8 | 97.0 |

Full figures: `results/lcz_v3/LCZv3_accuracy_summary.csv` and `LCZv3_accuracy_by_class_final.csv`.

## Index definitions

Cluster level, 500 m buffers, min–max rescaling across the clusters of one year (`_norm`):

* SVI  = [(1 − Wealth_norm) + Age_norm + Housing_norm] / 3   (Eq. 1; wealth enters as deprivation)
* TSI  = minmax(LST_norm + NDBI_norm − NDVI_norm)              (Eq. 3)
* CHVI = (SVI + TSI) / 2                                       (Eq. 4)
* Thermal inequality (Q3): generalized concentration index of LST over the SVI rank,
  GC = 2 cov(LST, R), decomposed after Wagstaff et al. (2003); bootstrap CIs (2,000 resamples).

Interpolated surfaces (script 11, `results/rasters/`) are display aids only; all reported statistics
use the cluster-level values.

## Data availability

* Landsat 8–9 Collection 2, MODIS MOD11A1, WorldPop, VIIRS, TerraClimate, SRTM, HydroRIVERS,
  GHS-BUILT-H and Dynamic World are public (see the manuscript, Table 1).
* The interpreted LCZ sites and the validation neighbourhoods are in `data/lcz_sites/`.
* DHS household records and DHS cluster coordinates are **not redistributed** (DHS Program
  terms of use); request them at https://dhsprogram.com. Scripts 01, 06–09, 11, 14 and 15 need them.
  Only aggregated results (by LCZ class) are published here.

## Citation

See `CITATION.cff`. Each release is archived on Zenodo with its own DOI; the concept DOI
[10.5281/zenodo.24373983](https://doi.org/10.5281/zenodo.24373983) always resolves to the latest version.

## License

MIT
