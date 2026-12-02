# bamako-thermal-inequity-lcz
Python pipeline for multi-date LCZ-LST-DHS thermal inequity analysis in Bamako, Mali (2014/2018/2024): CHVI, Landsat-MODIS validation, MGWR, XGBoost-SHAP, and LCZ trajectory analysis.
## Revision outputs (v1.0.2)

| File | Content |
|---|---|
| `scripts/03b_xgboost_shap_validated.py` | Validated XGBoost-SHAP analysis (global and class-specific models, random and spatial-block CV, baseline, fold-level export) |
| `scripts/04_mgwr_pipeline_moran_fixed.py` | MGWR pipeline with corrected residual Moran's I |
| `results/revision_2026-12/LCZ_filter_radius_effects.xlsx` | Effect of majority-filter radius on LCZ class areas |
| `results/revision_2026-12/MGWR_residual_Moran_results.csv` | Residual Moran's I (k = 4, 8, 16) |
| `results/revision_2026-12/XGBoost_validation_revised.xlsx` | Fold-level validation, aggregation rules, SHAP summaries |
| `results/revision_2026-12/CHVI_LCZ_bootstrap_weights_{2018,2024}.xlsx` | Bootstrap CIs and weight sensitivity of LCZ mean CHVI |

DHS microdata and cluster coordinates are not redistributed; request them from The DHS Program (https://dhsprogram.com).
