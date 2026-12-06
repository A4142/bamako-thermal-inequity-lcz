# Input data

## Distributed here

`lcz_sites/` — training and validation data of the v3 LCZ classification:

| File | Content |
|---|---|
| `S_{2014,2018,2024}.json` | interpreted 150 m sites as used in Earth Engine: `[lon, lat, class code, set]` (set 0 = training, 1 = validation) |
| `sites_interpreted_{year}.csv` | same sites with id, label, stratum of the candidate draw |
| `validation_neighbourhoods.geojson` | the 76 held-out neighbourhoods (with a 150 m buffer) from which validation sites were drawn; no training site lies inside them |
| `common_valid_mask.tif` | 30 m common grid, EPSG:32629 (931 × 971 cells); 1 = cell valid in all three years (904,001 cells, 812.17 km²) |

Sites were interpreted on Esri World Imagery Wayback releases of the matching year (2015 release for 2014,
2018 and 2024 releases), with Google Earth historical imagery as a check.

## Not distributed (place here to re-run)

* `Bamako_LST_{2014,2018,2024}_30m_UTM29N.tif` — Landsat 8–9 C2 L2 LST (°C), from Google Earth Engine.
* `Rands.xls` — 65,535 random sample points with per-year LST, NDVI, NDBI, MNDWI, albedo, PD, NTL, etc.
* `MGWR_Coefficients_{year}.csv` — MGWR local estimates written by script 04.
* `mli_admbnda_adm3_1m_gov_20211110b.shp` — OCHA COD-AB Mali administrative boundaries (maps only).
* DHS household recodes and the cluster tables `Cluster_Vulnerability_Results.csv` (2018) and
  `Cluster_Vulnerability_Results_2024.csv` (2023–24). They contain DHS (displaced) GPS coordinates and are
  **not redistributed** under the DHS Program terms; request access at https://dhsprogram.com.
