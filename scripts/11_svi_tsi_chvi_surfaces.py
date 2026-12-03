"""
11_svi_tsi_chvi_surfaces.py
===========================
Interpolated SVI, TSI and CHVI surfaces (GeoTIFF) for display and for reproducing
Fig. 16 and Fig. A.3 (c-d) in ArcGIS Pro (manuscript Section 3.3.3).

Index definitions (cluster level, 500 m buffers, min-max rescaling across the clusters of
one year, written X_norm):
  Eq. 1  SVI  = [(1 - Wealth_norm) + Age_norm + Housing_norm] / 3      (no further rescaling)
  Eq. 3  TSI  = minmax(LST_norm + NDBI_norm - NDVI_norm)
  Eq. 4  CHVI = (SVI + TSI) / 2
The script recomputes the three indices from their components and checks them against the
values stored in the cluster tables.

Interpolation (display only): cubic scipy.interpolate.griddata on a 100 m grid in
EPSG:32629 covering the LCZ study area; cells where the cubic interpolant is undefined
(outside the convex hull of the clusters) are filled by linear, then nearest-neighbour
interpolation; values are masked to the common LCZ valid mask. Cubic interpolation is not
range-preserving, so surfaces can fall outside the cluster range (interpolation overshoot).

Rasters are written north-up with rows ordered from north to south, consistent with
their geotransform (an earlier export had rows in reverse order).

Usage
  python 11_svi_tsi_chvi_surfaces.py <clusters_2018.csv> <clusters_2024.csv> \
         <Bamako_LCZ_2014_final_r5_bclean_commongrid.tif> <out_dir>
The cluster tables contain displaced DHS cluster coordinates and are NOT redistributed.

Outputs per year (YYYY = 2018, 2024), float32, nodata -9999 unless stated:
  SVI_YYYY_500m_interp.tif, TSI_YYYY_500m_interp.tif, CHVI_YYYY_500m_interp.tif
  CHVI_YYYY_500m_classes.tif   uint8: 1 = <0 (overshoot), 2 = 0-0.1, ..., 8 = 0.6-0.7, 9 = >0.7; 0 = nodata
  Extrapolation_mask_YYYY.tif  uint8: 1 = outside the clusters' convex hull (nearest-neighbour fill), 0 = inside, 255 = nodata
  Surface_ranges.csv           cluster range, surface range, share of overshoot and of extrapolation
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
from scipy.interpolate import griddata
from scipy.spatial import Delaunay

C18, C24, TEMPLATE = map(Path, sys.argv[1:4])
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("results/chvi_surfaces")
OUT.mkdir(parents=True, exist_ok=True)
CELL = 100.0
NODATA = -9999.0

COLS = {2018: dict(lst='LST_500', ndvi='NDVI_500', ndbi='NDBI_500',
                   svi='SVI_500', tsi='TSI_500', chvi='CHVI_500'),
        2024: dict(lst='LST_500m', ndvi='NDVI_500m', ndbi='NDBI_500m',
                   svi='SVI', tsi='TSI_500m', chvi='CHVI_500m')}


def mm(s):
    return (s - s.min()) / (s.max() - s.min())


with rasterio.open(TEMPLATE) as t:
    lcz, ltr, crs = t.read(1), t.transform, t.crs
H, W = lcz.shape
x0, y1 = ltr.c, ltr.f
x1, y0 = ltr.c + W * ltr.a, ltr.f + H * ltr.e
gx = np.arange(x0 + CELL / 2, x1, CELL)
gy = np.arange(y1 - CELL / 2, y0, -CELL)            # north -> south
GX, GY = np.meshgrid(gx, gy)
ci = np.clip(((GX - ltr.c) / ltr.a).astype(int), 0, W - 1)
ri = np.clip(((GY - ltr.f) / ltr.e).astype(int), 0, H - 1)
study = lcz[ri, ci] > 0
out_tr = from_origin(x0, y1, CELL, CELL)
to_utm = Transformer.from_crs(4326, 32629, always_xy=True)


def interp(px, py, v):
    pts = np.c_[px, py]
    z = griddata(pts, v, (GX, GY), method='cubic')
    z = np.where(np.isnan(z), griddata(pts, v, (GX, GY), method='linear'), z)
    return np.where(np.isnan(z), griddata(pts, v, (GX, GY), method='nearest'), z)


def write(name, arr, dtype, nodata):
    prof = dict(driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype=dtype,
                crs=crs, transform=out_tr, nodata=nodata, compress='lzw')
    with rasterio.open(OUT / name, 'w', **prof) as d:
        d.write(arr.astype(dtype), 1)


rows = []
for year, path in ((2018, C18), (2024, C24)):
    c = COLS[year]
    d = pd.read_csv(path)
    svi = ((1 - mm(d.Wealth_Index)) + mm(d.Age_Vulnerability_Pct) + mm(d.Housing_Deprivation_Index)) / 3
    tsi = mm(mm(d[c['lst']]) + mm(d[c['ndbi']]) - mm(d[c['ndvi']]))
    chvi = (svi + tsi) / 2
    for nm, v in (('SVI', svi), ('TSI', tsi), ('CHVI', chvi)):
        diff = np.abs(v - d[c[nm.lower()]]).max()
        print(f"{year} {nm}: max |recomputed - stored| = {diff:.2e}")
    px, py = to_utm.transform(d.LONGNUM.values, d.LATNUM.values)
    hull = Delaunay(np.c_[px, py]).find_simplex(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape) >= 0
    write(f"Extrapolation_mask_{year}.tif", np.where(study, (~hull).astype(int), 255), 'uint8', 255)
    for nm, v in (('SVI', svi.values), ('TSI', tsi.values), ('CHVI', chvi.values)):
        z = interp(px, py, v)
        zz = z[study]
        write(f"{nm}_{year}_500m_interp.tif", np.where(study, z, NODATA), 'float32', NODATA)
        rows.append(dict(year=year, index=nm, n_clusters=len(v),
                         cluster_min=v.min(), cluster_max=v.max(),
                         surface_min=zz.min(), surface_max=zz.max(),
                         pct_area_beyond_cluster_range=100 * np.mean((zz < v.min()) | (zz > v.max())),
                         pct_area_outside_0_1=100 * np.mean((zz < 0) | (zz > 1)),
                         pct_area_extrapolated=100 * np.mean(~hull[study])))
        if nm == 'CHVI':
            bins = [-np.inf, 0, .1, .2, .3, .4, .5, .6, .7, np.inf]
            cls = np.digitize(z, bins[1:-1]) + 1
            write(f"CHVI_{year}_500m_classes.tif", np.where(study, cls, 0), 'uint8', 0)
pd.DataFrame(rows).round(4).to_csv(OUT / "Surface_ranges.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
