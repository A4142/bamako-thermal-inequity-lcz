"""LST and SUHII by LCZ (Tables 2-3), hybrid-subclass statistics (Table A.12) and
Delta-LST by mapped LCZ trajectory (Table A.13, Fig. 10a), all on the FINAL LCZ maps.

Usage:
    python 12_lst_suhii_by_lcz_and_trajectories.py <lcz_dir> <lst_dir> <Rands.xls> <out_dir>

Inputs
    lcz_dir   Bamako_LCZ_{2014,2018,2024}_final_r5_bclean_commongrid.tif (script 10; codes 1..15 =
              LCZ 3, 3_7, 5, 5_6, 6, 7, 9, 10, A, B, C, D, E, F, G; 0 = outside the common mask)
    lst_dir   Bamako_LST_{2014,2018,2024}_30m_UTM29N.tif (Landsat C2 L2 LST, degC, EPSG:32629)
    Rands.xls 65,535 random sample points (POINT_X/POINT_Y in WGS84) with LST_, NDVI_, NDBI_,
              Albedo_, PD_, NTL_ columns per year (the sample used by scripts 03b and 05)

Rules
    * 2014 and 2024 class statistics use every valid 30 m pixel of the final LCZ maps (LST resampled
      to the LCZ grid by nearest neighbour). 2018 statistics use the sample points, which carry the
      2018 LST used throughout the study (the 2018 raster in lst_dir is a different acquisition).
    * SUHII = LST - median LST of LCZ D in the same year and support (pixels or points).
    * Sample points with LST = 0 (missing) in a year are dropped for that year; for trajectories,
      points missing in 2014 or 2024 are dropped (952 points, leaving 64,583).
    * Trajectories follow Table A.14, Stable first.
"""
import sys, os
import numpy as np, pandas as pd, rasterio
from rasterio.warp import reproject, Resampling
from pyproj import Transformer
from scipy.stats import kruskal

LCZ_DIR, LST_DIR, RANDS, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
NAMES = ['LCZ 3', 'LCZ 37', 'LCZ 5', 'LCZ 56', 'LCZ 6', 'LCZ 7', 'LCZ 9', 'LCZ 10',
         'LCZ A', 'LCZ B', 'LCZ C', 'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G']
NATURAL = set(NAMES[8:])
D_CODE = 12

pts = pd.read_excel(RANDS, engine='xlrd')
X, Y = Transformer.from_crs(4326, 32629, always_xy=True).transform(pts.POINT_X.values, pts.POINT_Y.values)

def lcz_path(y): return os.path.join(LCZ_DIR, f'Bamako_LCZ_{y}_final_r5_bclean_commongrid.tif')
def point_labels(y):
    with rasterio.open(lcz_path(y)) as s:
        return np.array([v[0] for v in s.sample(zip(X, Y))])

# ---- Tables 2 and 3 ------------------------------------------------------------------------
rows = []
for y in (2014, 2018, 2024):
    if y == 2018:
        lab = point_labels(y); v = pts[f'LST_{y}'].astype(float).values
        ok = (lab > 0) & (v > 0); L, V = lab[ok], v[ok]; support = 'sample points'
    else:
        with rasterio.open(lcz_path(y)) as s:
            lcz = s.read(1); tr, crs = s.transform, s.crs
        with rasterio.open(os.path.join(LST_DIR, f'Bamako_LST_{y}_30m_UTM29N.tif')) as s:
            g = np.full(lcz.shape, np.nan, 'float32')
            reproject(s.read(1).astype('float32'), g, src_transform=s.transform, src_crs=s.crs,
                      src_nodata=s.nodata, dst_transform=tr, dst_crs=crs, dst_nodata=np.nan,
                      resampling=Resampling.nearest)
        ok = np.isfinite(g) & (lcz > 0); L, V = lcz[ok], g[ok]; support = '30 m pixels'
    ref = float(np.median(V[L == D_CODE]))
    for k, n in enumerate(NAMES, 1):
        x = V[L == k]
        rows.append(dict(year=y, LCZ=n, support=support, n=len(x),
                         LST_mean=x.mean() if len(x) else np.nan,
                         LST_SD=x.std(ddof=1) if len(x) > 1 else np.nan,
                         SUHII_mean=(x - ref).mean() if len(x) else np.nan,
                         LCZD_median=ref, n_LCZD=int((L == D_CODE).sum())))
t23 = pd.DataFrame(rows)
t23.round(4).to_csv(os.path.join(OUT, 'Table2_3_LST_SUHII_final_LCZ.csv'), index=False)
print(t23.groupby('year')[['LCZD_median', 'n_LCZD']].first())

# ---- Table A.12 (hybrid subclasses at sample points) -----------------------------------------
labs = {y: point_labels(y) for y in (2014, 2018, 2024)}
a12 = []
for y in (2014, 2018, 2024):
    for code, name in ((2, 'LCZ 37'), (4, 'LCZ 56')):
        m = labs[y] == code; r = {'LCZ': name, 'year': y, 'n_sample_points': int(m.sum())}
        for v in ('NDVI', 'NDBI', 'Albedo'):
            x = pts.loc[m, f'{v}_{y}'].astype(float)
            r[f'{v}_mean'], r[f'{v}_SD'] = x.mean(), x.std()
        a12.append(r)
pd.DataFrame(a12).round(4).to_csv(os.path.join(OUT, 'TableA12_final_LCZ.csv'), index=False)

# ---- Table A.13 (trajectories 2014 -> 2024) --------------------------------------------------
def traj(a, b):
    if a == 0 or b == 0: return None
    a, b = NAMES[a - 1], NAMES[b - 1]
    if a == b: return 'Stable'
    if a in NATURAL and b not in NATURAL: return 'Urban Expansion'
    if a not in NATURAL and b not in NATURAL: return 'Urban Densification'
    if a not in NATURAL and b in NATURAL: return 'Apparent vegetation-transition'
    return 'Other Transitions'
pts['trajectory'] = [traj(a, b) for a, b in zip(labs[2014], labs[2024])]
ok = (pts.LST_2014 > 0) & (pts.LST_2024 > 0) & pts.trajectory.notna()
df = pd.DataFrame({'trajectory': pts.trajectory,
                   'dLST': pts.LST_2024 - pts.LST_2014, 'dNDVI': pts.NDVI_2024 - pts.NDVI_2014,
                   'dNDBI': pts.NDBI_2024 - pts.NDBI_2014, 'dPop': pts.PD_2024 - pts.PD_2014,
                   'dVNL': pts.NTL_2024 - pts.NTL_2014})[ok]
a13 = df.groupby('trajectory').agg(n=('dLST', 'size'), dLST=('dLST', 'mean'), dNDVI=('dNDVI', 'mean'),
                                   dNDBI=('dNDBI', 'mean'), dPop=('dPop', 'mean'), dVNL=('dVNL', 'mean'))
H = kruskal(*[df.loc[df.trajectory == k, 'dLST'] for k in a13.index])
a13.round(4).to_csv(os.path.join(OUT, 'TableA13_final_LCZ.csv'))
print(a13.round(2)); print(f'Kruskal-Wallis H = {H.statistic:.2f}, p = {H.pvalue:.3g}, N = {len(df)}, '
                           f'epsilon^2 = {H.statistic / (len(df) - 1):.3f}')
