"""
13_lcz_v3_postprocess_accuracy.py
=================================
LCZ maps v3 (revision 3, December 2026): post-processing and accuracy assessment of the random-forest
maps produced in Google Earth Engine by gee/lcz_v3_classification.js (one run per year).

Inputs
  GEE_DIR    LCZ_{2014,2018,2024}_v3.tif  raw GEE classifications (EPSG:32629, 30 m; codes 1..16)
  GRID       common_valid_mask.tif        30 m common grid (904,001 valid cells, 812.17 km2; 1 = valid)
  SITES_DIR  S_{year}.json                interpreted 150 m sites: [lon, lat, class code, set] (set 0 = train, 1 = validation)
  OUT        output folder

Codes: 1 LCZ 3, 2 LCZ 3_7, 3 LCZ 5, 4 LCZ 5_6, 5 LCZ 6, 6 LCZ 7, 7 LCZ 9, 8 LCZ 10, 9 A, 10 B, 11 C, 12 D, 13 E, 14 F,
       15 G, 16 LCZ 7_F (lightweight low-rise compounds on exposed soil).

Steps
  1. Nearest-neighbour resampling of each GEE map to the common grid; cells outside the valid mask set to 0.
  2. Circular majority filter, radius 5 cells, and one-cell two-way boundary cleaning (lcz_filters.py).
  3. Accuracy at the validation sites (25 cells per site): cell level and site level (majority of the 25 cells), for
     the unfiltered and final maps: OA, Cohen's kappa, OA over built classes (OA_urban), built/natural OA (OA_bu) and
     OA with LCZ 3 and LCZ 3_7 merged; PA, UA and F1 per class and confusion matrices (final maps, cell level).
  Tables A.1-A.4 (accuracy), A.5 (areas), A.15 (filter radius).
  4. Class areas (km2) of the final maps, and of the unfiltered maps and majority filters r = 3, 5, 7 (Table A.15).

Usage
  python 13_lcz_v3_postprocess_accuracy.py <GEE_DIR> <GRID> <SITES_DIR> <OUT>
"""
import sys, os, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import rowcol
from pyproj import Transformer
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, str(Path(__file__).parent))
from lcz_filters import majority, boundary_clean

GEE, GRID, SITES, OUT = map(Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
YEARS = (2014, 2018, 2024)
NAMES = ['LCZ 3', 'LCZ 3_7', 'LCZ 5', 'LCZ 5_6', 'LCZ 6', 'LCZ 7', 'LCZ 9', 'LCZ 10', 'LCZ A', 'LCZ B', 'LCZ C',
         'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G', 'LCZ 7_F']
BUILT = [1, 2, 3, 4, 5, 6, 7, 8, 16]

with rasterio.open(GRID) as g:
    prof = g.profile; valid = g.read(1) == 1
TR, H, W = prof['transform'], prof['height'], prof['width']
cell_km2 = abs(TR.a * TR.e) / 1e6
tf = Transformer.from_crs('EPSG:4326', prof['crs'], always_xy=True)

def metrics(ref, pr):
    ok = pr > 0; ref, pr = ref[ok], pr[ok]; u = np.isin(ref, BUILT)
    comp = lambda a: np.where(np.isin(a, [1, 2]), 1, a)
    return dict(n=len(ref), OA=100 * (ref == pr).mean(), kappa=cohen_kappa_score(ref, pr),
                OA_urban=100 * (ref[u] == pr[u]).mean(),
                OA_builtnatural=100 * (np.isin(ref, BUILT) == np.isin(pr, BUILT)).mean(),
                OA_3and37merged=100 * (comp(ref) == comp(pr)).mean())

summ, percls, areas, filt = [], [], {}, {}
prof_out = dict(prof, dtype='uint8', nodata=0, count=1, compress='lzw')
with pd.ExcelWriter(OUT / 'LCZv3_confusion_matrices_final_cells.xlsx') as xw:
    for y in YEARS:
        with rasterio.open(GEE / f'LCZ_{y}_v3.tif') as s:
            raw = np.zeros((H, W), 'uint8')
            reproject(s.read(1), raw, src_transform=s.transform, src_crs=s.crs, dst_transform=TR, dst_crs=prof['crs'],
                      resampling=Resampling.nearest)
        raw[~valid] = 0
        fin = boundary_clean(majority(raw, 5)); fin[~valid] = 0
        for r_ in (3, 5, 7):  # Table A.15: effect of the filter radius on class areas
            mr = majority(raw, r_); mr[~valid] = 0
            filt[(y, f'r = {r_}')] = [(mr == k).sum() * cell_km2 for k in range(1, 17)]
        filt[(y, 'Unfilt.')] = [(raw == k).sum() * cell_km2 for k in range(1, 17)]
        filt[(y, 'Final')] = [(fin == k).sum() * cell_km2 for k in range(1, 17)]
        for nm, a in (('unfiltered', raw), ('final_r5_bclean', fin)):
            with rasterio.open(OUT / f'Bamako_LCZv3_{y}_{nm}_commongrid.tif', 'w', **prof_out) as d: d.write(a, 1)
        areas[y] = [(fin == k).sum() * cell_km2 for k in range(1, 17)]
        S = json.load(open(SITES / f'S_{y}.json'))
        rr, cc, yy, sid = [], [], [], []
        for i, (lo, la, c, st) in enumerate(S):
            if st != 1: continue
            X, Y = tf.transform(lo, la); r, col = rowcol(TR, X, Y)
            for dr in range(-2, 3):
                for dc in range(-2, 3): rr.append(r + dr); cc.append(col + dc); yy.append(c); sid.append(i)
        rr, cc, yy, sid = map(np.array, (rr, cc, yy, sid))
        for nm, a in (('unfiltered', raw), ('final', fin)):
            pr = a[rr, cc]
            summ.append(dict(year=y, map=nm, level='cell', **metrics(yy, pr)))
            df = pd.DataFrame(dict(s=sid, y=yy, p=pr)); df = df[df.p > 0]
            gs = df.groupby('s').agg(y=('y', 'first'), p=('p', lambda v: np.bincount(v).argmax()))
            summ.append(dict(year=y, map=nm, level='site', **metrics(gs.y.values, gs.p.values)))
        pr = fin[rr, cc]; ok = pr > 0; ref, pr = yy[ok], pr[ok]
        used = [k for k in range(1, 17) if (ref == k).any() or (pr == k).any()]
        cm = pd.crosstab(pd.Categorical(ref, used), pd.Categorical(pr, used), dropna=False)
        cm.index = cm.columns = [NAMES[k - 1] for k in used]; cm.to_excel(xw, sheet_name=str(y))
        for k in used:
            R, P, T = (ref == k).sum(), (pr == k).sum(), ((ref == k) & (pr == k)).sum()
            if R == 0: continue
            pa = T / R; ua = T / P if P else np.nan
            percls.append(dict(year=y, LCZ=NAMES[k - 1], n_val_cells=int(R), PA=100 * pa, UA=100 * ua if P else np.nan,
                               F1=200 * pa * ua / (pa + ua) if P and pa + ua > 0 else 0.0))
pd.DataFrame(summ).round(3).to_csv(OUT / 'LCZv3_accuracy_summary.csv', index=False)
pd.DataFrame(percls).round(1).to_csv(OUT / 'LCZv3_accuracy_by_class_final.csv', index=False)
pd.DataFrame(areas, index=NAMES).round(2).to_csv(OUT / 'LCZv3_areas_km2.csv')
ft = pd.DataFrame(filt, index=pd.Index(NAMES, name='LCZ'))
ft = ft[[(y, c) for y in YEARS for c in ('Unfilt.', 'r = 3', 'r = 5', 'r = 7', 'Final')]]
ft.round(2).to_csv(OUT / 'TableA15_filter_effect_LCZv3.csv')
print(pd.DataFrame(summ).query("map == 'final' and level == 'site'").round(3).to_string(index=False))
