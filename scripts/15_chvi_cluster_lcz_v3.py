"""
15_chvi_cluster_lcz_v3.py
=========================
Assigns the dominant v3 LCZ class within 250, 500, 1,000, 1,500 and 2,000 m of each DHS cluster
(2018 clusters on the 2018 map, 2023-24 clusters on the 2024 map) and overwrites the LCZ_<radius>
columns of private copies of the cluster tables. Scripts 06, 07 and 08 are then run in OUT to obtain
Table A.7 and Figs A.2 and A.5 with the v3 classes (LCZ 7_F included).

The cluster tables contain displaced DHS coordinates and are NOT redistributed; OUT must stay private.

Usage
  python 15_chvi_cluster_lcz_v3.py <LCZ_V3_DIR> <clusters_2018.csv> <clusters_2024.csv> <OUT>
  cd <OUT> && python <repo>/scripts/06_chvi_500m_bootstrap_buffer_sensitivity.py \
           && python <repo>/scripts/07_fig_A2_chvi_robustness.py && python <repo>/scripts/08_fig_A5_buffer_sensitivity.py
"""
import sys, os
import numpy as np, pandas as pd, rasterio
from rasterio.transform import rowcol
from pyproj import Transformer

LCZ_DIR, C18, C24, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
TAG = ['LCZ3', 'LCZ37', 'LCZ5', 'LCZ56', 'LCZ6', 'LCZ7', 'LCZ9', 'LCZ10', 'LCZA', 'LCZB', 'LCZC', 'LCZD', 'LCZE', 'LCZF', 'LCZG', 'LCZ7F']
to_utm = Transformer.from_crs(4326, 32629, always_xy=True)

def dominant(df, lcz, TR, rad):
    H, W = lcz.shape; x, y = to_utm.transform(df.LONGNUM.values, df.LATNUM.values); r, c = rowcol(TR, x, y)
    R = int(np.ceil(rad / 30)); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; disk = (xx ** 2 + yy ** 2) * 900 <= rad ** 2
    out = []
    for ri, ci in zip(r, c):
        win = np.zeros(disk.shape, 'uint8'); r0, c0 = ri - R, ci - R
        rs, re, cs, ce = max(r0, 0), min(ri + R + 1, H), max(c0, 0), min(ci + R + 1, W)
        if rs < re and cs < ce: win[rs - r0:re - r0, cs - c0:ce - c0] = lcz[rs:re, cs:ce]
        v = win[disk & (win > 0)]
        out.append(TAG[np.bincount(v, minlength=17)[1:].argmax()] if len(v) else None)
    return out

for path, year, suffix, name in ((C18, 2018, '', 'Cluster_Vulnerability_Results.csv'),
                                 (C24, 2024, 'm', 'Cluster_Vulnerability_Results_2024.csv')):
    with rasterio.open(os.path.join(LCZ_DIR, f'Bamako_LCZv3_{year}_final_r5_bclean_commongrid.tif')) as s:
        lcz, TR = s.read(1), s.transform
    df = pd.read_csv(path)
    for rad in (250, 500, 1000, 1500, 2000):
        df[f'LCZ_{rad}{suffix}'] = dominant(df, lcz, TR, rad)
    df.to_csv(os.path.join(OUT, name), index=False)
    print(year, df[f'LCZ_500{suffix}'].value_counts().to_dict())
