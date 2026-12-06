"""
16_mgwr_by_lcz_v3.py
====================
Class summaries of the MGWR local results (Tables A.8-A.10) with the v3 LCZ maps: the 5,000 MGWR
sample points of each year (MGWR_Coefficients_<year>.csv written by script 04: POINT_X/POINT_Y in WGS84,
Local_R2 and Beta_* columns) are relabelled from the final v3 map of the same year; classes with
n >= 10 points are reported (mean local R2 and mean coefficients).

Usage
  python 16_mgwr_by_lcz_v3.py <MGWR_DIR> <LCZ_V3_DIR> <OUT>
"""
import sys, os
import numpy as np, pandas as pd, rasterio
from rasterio.transform import rowcol
from pyproj import Transformer

MG, LCZ_DIR, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
NAMES = ['LCZ 3', 'LCZ 3_7', 'LCZ 5', 'LCZ 5_6', 'LCZ 6', 'LCZ 7', 'LCZ 9', 'LCZ 10', 'LCZ A', 'LCZ B', 'LCZ C',
         'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G', 'LCZ 7_F']
to_utm = Transformer.from_crs(4326, 32629, always_xy=True)
res = {}
for y in (2014, 2018, 2024):
    m = pd.read_csv(os.path.join(MG, f'MGWR_Coefficients_{y}.csv'))
    with rasterio.open(os.path.join(LCZ_DIR, f'Bamako_LCZv3_{y}_final_r5_bclean_commongrid.tif')) as s:
        lcz, TR = s.read(1), s.transform
    x, yv = to_utm.transform(m.POINT_X.values, m.POINT_Y.values); r, c = rowcol(TR, x, yv)
    v = lcz[np.clip(r, 0, lcz.shape[0] - 1), np.clip(c, 0, lcz.shape[1] - 1)]
    m['LCZv3'] = [NAMES[i - 1] if i > 0 else None for i in v]
    b = [k for k in m.columns if k.startswith('Beta_')]
    t = m.groupby('LCZv3').agg(n=('Local_R2', 'size'), mean_local_R2=('Local_R2', 'mean'), **{k: (k, 'mean') for k in b})
    res[y] = t[t.n >= 10]
pd.concat(res, names=['year']).round(3).to_csv(os.path.join(OUT, 'TablesA8_A10_MGWR_by_LCZv3.csv'))
print(pd.concat(res, names=['year']).round(2).to_string())
