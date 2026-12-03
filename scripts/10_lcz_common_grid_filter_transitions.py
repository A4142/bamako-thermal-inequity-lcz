"""
10_lcz_common_grid_filter_transitions.py
=======================================
Reconciled LCZ post-processing, class areas and transition matrices (manuscript
Section 3.1, Section 4.2, Fig. 10, Tables A.5 and A.15).

Steps
  1. Read the unfiltered random-forest LCZ maps (2014, 2018, 2024) and their class codes
     (ArcGIS *.tif.vat.dbf files are not needed: the code order is fixed below and was
     checked against the attribute tables).
  2. Put the three maps on one 30 m grid (the 2014 grid, EPSG:32629). The 2024 map, whose
     grid differs by one column and a slightly smaller cell size, is resampled to it by
     nearest neighbour (cell centres).
  3. Keep one common valid mask: the cells valid (code > 0) in all three years.
  4. Circular focal-majority filter, radius r = 3, 5, 7 cells (disks of 29, 81, 149 cells);
     r = 5 is retained.
  5. One-cell, two-way boundary cleaning (expand-shrink with priority to larger classes,
     after ArcGIS Spatial Analyst "Boundary Clean", DESCEND / TWO_WAY), re-implemented here.
  6. Class areas for every stage, and full-raster cross-tabulation of the final maps
     (cell counts, km2, row %). Row totals equal the origin-year areas and column totals
     the destination-year areas.

Usage
  python 10_lcz_common_grid_filter_transitions.py <dir_with_Bamako_LCZ_Map_Final_YYYY.tif> <out_dir>

Outputs (out_dir)
  Bamako_LCZ_<year>_final_r5_bclean_commongrid.tif   final LCZ maps (uint8, codes in Codes sheet)
  LCZ_areas_transitions_reconciled.xlsx              pipeline, areas, Table A.15, matrices
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.signal import fftconvolve

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/lcz")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/lcz")
OUT.mkdir(parents=True, exist_ok=True)
YEARS = (2014, 2018, 2024)

# class names in raster-code order (code 1 = first name), from the .vat.dbf tables
N16 = ['LCZ 10', 'LCZ 27', 'LCZ 3', 'LCZ 37', 'LCZ 5', 'LCZ 56', 'LCZ 6', 'LCZ 7', 'LCZ 9',
       'LCZ A', 'LCZ B', 'LCZ C', 'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G']
N17 = ['LCZ 10', 'LCZ 2', 'LCZ 27', 'LCZ 3', 'LCZ 37', 'LCZ 5', 'LCZ 56', 'LCZ 6', 'LCZ 7',
       'LCZ 9', 'LCZ A', 'LCZ B', 'LCZ C', 'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G']
NAMES = {2014: N16, 2018: N17, 2024: N17}
ORDER = ['LCZ 3', 'LCZ 37', 'LCZ 5', 'LCZ 56', 'LCZ 6', 'LCZ 7', 'LCZ 9', 'LCZ 10', 'LCZ A',
         'LCZ B', 'LCZ C', 'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G', 'LCZ 2', 'LCZ 27']
UID = {n: i + 1 for i, n in enumerate(ORDER)}          # unified output codes
K = ORDER[:15]                                         # classes kept after filtering


def to_uid(a, year):
    lut = np.zeros(32, int)
    for i, n in enumerate(NAMES[year], 1):
        lut[i] = UID[n]
    return lut[a]


def majority(a, rad):
    """Circular focal majority; nodata (0) ignored; ties keep the class reached first."""
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    k = (xx ** 2 + yy ** 2 <= rad ** 2).astype(float)
    out, best = a.copy(), np.zeros(a.shape)
    for c in np.unique(a[a > 0]):
        cnt = fftconvolve((a == c).astype(float), k, mode='same')
        m = cnt > best + 0.5
        out[m] = c
        best = np.maximum(best, cnt)
    out[a == 0] = 0
    return out


def boundary_clean(a):
    """One-cell two-way expand-shrink, priority to classes with larger total area."""
    codes = [c for c in np.unique(a[a > 0])]
    area = {c: np.sum(a == c) for c in codes}
    rank = np.zeros(a.max() + 1, int)
    for i, c in enumerate(sorted(codes, key=lambda c: -area[c])):
        rank[c] = len(codes) - i
    inv = np.where(rank > 0, len(codes) + 1 - rank, 0)

    def expand(x, rk):
        out = x.copy()
        best = np.where(x > 0, rk[x], 0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                s = np.roll(np.roll(x, dy, 0), dx, 1)
                rs = np.where(s > 0, rk[s], 0)
                m = (rs > best) & (x > 0)
                out[m] = s[m]
                best = np.maximum(best, np.where(x > 0, rs, 0))
        return out

    b = expand(expand(a, rank), inv)
    b = expand(expand(b, inv), rank)
    b[a == 0] = 0
    return b


# ---- 1-3: common grid and mask -------------------------------------------------------
R = {}
for y in YEARS:
    with rasterio.open(SRC / f"Bamako_LCZ_Map_Final_{y}.tif") as r:
        R[y] = dict(a=r.read(1), tr=r.transform, crs=r.crs,
                    pa=abs(r.transform.a * r.transform.e) / 1e6)
g = R[2014]
H, W = g['a'].shape
tr, PA = g['tr'], g['pa']
rows, cols = np.mgrid[0:H, 0:W]
xs = tr.c + (cols + 0.5) * tr.a
ys = tr.f + (rows + 0.5) * tr.e
U = {2014: to_uid(R[2014]['a'], 2014), 2018: to_uid(R[2018]['a'], 2018)}
a24, t24 = R[2024]['a'], R[2024]['tr']
c24 = np.floor((xs - t24.c) / t24.a).astype(int)
r24 = np.floor((ys - t24.f) / t24.e).astype(int)
ok = (c24 >= 0) & (c24 < a24.shape[1]) & (r24 >= 0) & (r24 < a24.shape[0])
U[2024] = np.where(ok, to_uid(a24, 2024)[np.clip(r24, 0, a24.shape[0] - 1),
                                        np.clip(c24, 0, a24.shape[1] - 1)], 0)
common = (U[2014] > 0) & (U[2018] > 0) & (U[2024] > 0)
lost24 = (a24 > 0).sum() * R[2024]['pa'] - (U[2024] > 0).sum() * PA
for y in YEARS:
    U[y] = np.where(common, U[y], 0)
print(f"common mask: {common.sum()} cells = {common.sum() * PA:.2f} km2; "
      f"2024 area outside common grid: {lost24:.3f} km2")

# ---- 4-5: filter and clean ------------------------------------------------------------
FIL = {y: {r: majority(U[y], r) for r in (3, 5, 7)} for y in YEARS}
FIN = {y: boundary_clean(FIL[y][5]) for y in YEARS}


def areas(a):
    return np.array([np.sum(a == UID[n]) * PA for n in ORDER])


AR = {y: dict(unf=areas(U[y]), r3=areas(FIL[y][3]), r5=areas(FIL[y][5]),
              r7=areas(FIL[y][7]), fin=areas(FIN[y])) for y in YEARS}

prof = dict(driver='GTiff', height=H, width=W, count=1, dtype='uint8', crs=g['crs'],
            transform=tr, nodata=0, compress='lzw')
# standard WUDAPT colours (LCZ 3_7 and 5_6: intermediate hues), embedded for ArcGIS / QGIS
HEX = {'LCZ 3': '#FF0000', 'LCZ 37': '#FF8000', 'LCZ 5': '#FF6600', 'LCZ 56': '#FFA060',
       'LCZ 6': '#FF9955', 'LCZ 7': '#FAEE05', 'LCZ 9': '#FFCCAA', 'LCZ 10': '#555555',
       'LCZ A': '#006A00', 'LCZ B': '#00AA00', 'LCZ C': '#648525', 'LCZ D': '#B9DB79',
       'LCZ E': '#000000', 'LCZ F': '#FBF7AE', 'LCZ G': '#6A6AFF', 'LCZ 2': '#D10000', 'LCZ 27': '#C04000'}
CMAP = {0: (255, 255, 255, 0)}
CMAP.update({UID[n]: tuple(int(HEX[n][i:i + 2], 16) for i in (1, 3, 5)) + (255,) for n in ORDER})
for y in YEARS:
    with rasterio.open(OUT / f"Bamako_LCZ_{y}_final_r5_bclean_commongrid.tif", 'w', **prof) as d:
        d.write(FIN[y].astype('uint8'), 1)
        d.write_colormap(1, CMAP)


# ---- 6: transitions -------------------------------------------------------------------
def tmat(a, b):
    lut = np.full(32, -1)
    for j, n in enumerate(K):
        lut[UID[n]] = j
    M = np.zeros((15, 15), np.int64)
    np.add.at(M, (lut[a[common]], lut[b[common]]), 1)
    return M


TM = {f"{a}-{b}": tmat(FIN[a], FIN[b]) for a, b in ((2014, 2018), (2018, 2024), (2014, 2024))}
for p, M in TM.items():
    y0, y1 = map(int, p.split('-'))
    assert np.allclose(M.sum(1) * PA, AR[y0]['fin'][:15]) and np.allclose(M.sum(0) * PA, AR[y1]['fin'][:15])
    print(p, "row/column totals reproduce class areas")

with pd.ExcelWriter(OUT / "LCZ_areas_transitions_reconciled.xlsx") as xw:
    pd.DataFrame({'code': [UID[n] for n in ORDER], 'LCZ': ORDER}).to_excel(xw, 'Codes', index=False)
    a5 = pd.DataFrame({str(y): AR[y]['fin'][:15] for y in YEARS}, index=K).round(2)
    a5.loc['Total'] = [round(common.sum() * PA, 2)] * 3
    a5.to_excel(xw, 'TableA5_final_areas')
    a15 = pd.DataFrame({(str(y), k): AR[y][k] for y in YEARS for k in ('unf', 'r3', 'r5', 'r7', 'fin')},
                       index=ORDER).round(2)
    a15.to_excel(xw, 'TableA15_filter_vs_clean')
    pd.DataFrame({'item': ['common cells', 'common area km2', '2024 area outside common grid km2'],
                  'value': [int(common.sum()), round(common.sum() * PA, 2), round(lost24, 3)]}
                 ).to_excel(xw, 'Excluded_and_mask', index=False)
    for p, M in TM.items():
        df = pd.DataFrame(M, index=K, columns=K)
        df['Row total'] = df.sum(axis=1)
        df.loc['Column total'] = df.sum(axis=0)
        df.to_excel(xw, f'{p}_cells')
        (df * PA).round(3).to_excel(xw, f'{p}_km2')
        pd.DataFrame(100 * M / np.maximum(M.sum(1, keepdims=True), 1), index=K, columns=K
                     ).round(2).to_excel(xw, f'{p}_row_pct')
print("written to", OUT)
