// Mean GHS-BUILT-H building height by v3 LCZ class, 2018 (Table A.12 note; GHSL_height_by_LCZv3_2018.csv)
// Run after lcz_v3_classification.js with YEAR = 2018 (it defines `cl`, the classified image, and `aoi`),
// or replace `cl` by the exported map uploaded as an asset (results/lcz_v3/raw_gee/LCZ_2018_v3.tif).
// The map is smoothed with a circular modal filter of radius 5 pixels, as the final maps (majority r = 5).
var lczS = cl.focalMode({radius: 5, kernelType: 'circle', units: 'pixels'}).rename('LCZ');
var H = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_H/2018').select('built_height');
var st = H.addBands(lczS).reduceRegion({
  reducer: ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', true).combine(ee.Reducer.count(), '', true)
            .group({groupField: 1, groupName: 'LCZ'}),
  geometry: aoi, crs: 'EPSG:32629', scale: 30, maxPixels: 1e9, tileScale: 4});
print('GHS-BUILT-H (m) by LCZ code', st);
