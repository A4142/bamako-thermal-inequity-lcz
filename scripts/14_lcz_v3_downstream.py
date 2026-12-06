"""
14_lcz_v3_downstream.py
=======================
All analyses that depend on the LCZ maps, re-run on the v3 maps (revision 3, December 2026).

Inputs
  LCZ_DIR   Bamako_LCZv3_{2014,2018,2024}_final_r5_bclean_commongrid.tif
            (codes 1..16 = LCZ 3, 3_7, 5, 5_6, 6, 7, 9, 10, A, B, C, D, E, F, G, 7_F; 0 = outside)
  LST_DIR   Bamako_LST_{2014,2018,2024}_30m_UTM29N.tif (Landsat C2 L2 LST, degC)
  RANDS     Rands.xls, 65,535 sample points with LST_/NDVI_/NDBI_/PD_/NTL_<year>
  C18, C24  DHS cluster tables (displaced coordinates; not redistributed)

Steps (same rules as scripts 10 and 12, so that only the maps change)
  1. LST and SUHII by LCZ: 2014 and 2024 on every valid 30 m pixel, 2018 on the sample points
     (the 2018 LST used throughout the study). SUHII = LST - median LST of LCZ D, same year/support.
  1b. Table A.12: NDVI, NDBI, albedo, LST and population density of LCZ 3_7, 5_6, 7_F, 3 and F (sample points).
  2. Areas, 2014->2018, 2018->2024 and 2014->2024 transition matrices (km2) on the full grid.
  3. Delta-LST 2014->2024 by trajectory at the sample points (Stable, Urban Expansion,
     Urban Densification, Apparent vegetation-transition, Other). LCZ 7_F is a built class.
  4. Cluster LCZ: majority v3 class within 500 m of each DHS cluster (2018 clusters on the 2018 map,
     2023-24 clusters on the 2024 map); built-form shares within 500 m (compact = LCZ 3 + 3_7;
     LCZ 7_F; open/sparse = 6, 9; natural = A-G).
  5. CHVI by LCZ (mean, bootstrap 95% CI of the mean, 2000 resamples, seed 42).
  6. Q3, factors of thermal inequality (individual and grouped contributions, Table A.16): generalized concentration index of LST_500 over the SVI
     rank (GC = 2 cov(LST, R)), Wagstaff decomposition on NDVI, NDBI, MNDWI, population density,
     distance to the Niger, distance to the centre and the built-form shares of step 4;
     bootstrap CIs (2000 resamples). OLS of CHVI on the same determinants (HC3 errors).
"""
import sys, os, json
import numpy as np, pandas as pd, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import rowcol
from pyproj import Transformer
from scipy import ndimage
from scipy.stats import kruskal
import statsmodels.api as sm

LCZ_DIR, LST_DIR, RANDS, C18, C24, OUT = sys.argv[1:7]
os.makedirs(OUT, exist_ok=True)
NAMES = ['LCZ 3', 'LCZ 3_7', 'LCZ 5', 'LCZ 5_6', 'LCZ 6', 'LCZ 7', 'LCZ 9', 'LCZ 10',
         'LCZ A', 'LCZ B', 'LCZ C', 'LCZ D', 'LCZ E', 'LCZ F', 'LCZ G', 'LCZ 7_F']
NATURAL = {9, 10, 11, 12, 13, 14, 15}
D_CODE = 12
YEARS = (2014, 2018, 2024)

lcz = {}
for y in YEARS:
    with rasterio.open(os.path.join(LCZ_DIR, f'Bamako_LCZv3_{y}_final_r5_bclean_commongrid.tif')) as s:
        lcz[y] = s.read(1); TR, CRS = s.transform, s.crs
H, W = lcz[2014].shape
cell_km2 = abs(TR.a * TR.e) / 1e6
to_utm = Transformer.from_crs(4326, 32629, always_xy=True)

# ---------- 1. LST / SUHII by LCZ ----------------------------------------------------------
pts = pd.read_excel(RANDS, engine='xlrd')
PX, PY = to_utm.transform(pts.POINT_X.values, pts.POINT_Y.values)
pr, pc = rowcol(TR, PX, PY); pr, pc = np.asarray(pr), np.asarray(pc)
inside = (pr >= 0) & (pr < H) & (pc >= 0) & (pc < W)
plab = {y: np.where(inside, lcz[y][np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)], 0) for y in YEARS}
rows = []
for y in YEARS:
    if y == 2018:
        v = pts[f'LST_{y}'].astype(float).values; ok = (plab[y] > 0) & (v > 0)
        L, V, support = plab[y][ok], v[ok], 'sample points'
    else:
        with rasterio.open(os.path.join(LST_DIR, f'Bamako_LST_{y}_30m_UTM29N.tif')) as s:
            g = np.full((H, W), np.nan, 'float32')
            reproject(s.read(1).astype('float32'), g, src_transform=s.transform, src_crs=s.crs,
                      src_nodata=s.nodata, dst_transform=TR, dst_crs=CRS, dst_nodata=np.nan,
                      resampling=Resampling.nearest)
        ok = np.isfinite(g) & (lcz[y] > 0); L, V, support = lcz[y][ok], g[ok], '30 m pixels'
    ref = float(np.median(V[L == D_CODE]))
    for k, n in enumerate(NAMES, 1):
        x = V[L == k]
        rows.append(dict(year=y, LCZ=n, support=support, n=len(x), LST_mean=x.mean() if len(x) else np.nan,
                         LST_SD=x.std(ddof=1) if len(x) > 1 else np.nan,
                         SUHII_mean=(x - ref).mean() if len(x) else np.nan, LCZD_median=ref,
                         n_LCZD=int((L == D_CODE).sum())))
t23 = pd.DataFrame(rows); t23.round(4).to_csv(os.path.join(OUT, 'Table2_3_LST_SUHII_LCZv3.csv'), index=False)

# Table A.12: compact/lightweight subclasses and their parents at the sample points (n = all points of the class)
SUB = [('LCZ 3_7', 2), ('LCZ 5_6', 4), ('LCZ 7_F', 16), ('LCZ 3', 1), ('LCZ F', 14)]
a12 = []
for y in YEARS:
    for n, k in SUB:
        m = plab[y] == k
        r = dict(LCZ=n, year=y, n=int(m.sum()))
        for v in ('NDVI', 'NDBI', 'Albedo', 'LST', 'PD'):
            x = pts.loc[m, f'{v}_{y}'].astype(float)
            if v == 'LST': x = x[x > 0]  # LST = 0 marks a missing value
            r[f'{v}_mean'] = x.mean() if len(x) else np.nan; r[f'{v}_SD'] = x.std(ddof=1) if len(x) > 1 else np.nan
        a12.append(r)
pd.DataFrame(a12).round(3).to_csv(os.path.join(OUT, 'TableA12_subclasses_LCZv3.csv'), index=False)

# ---------- 2. Areas and transitions ---------------------------------------------------------
areas = pd.DataFrame({y: [(lcz[y] == k).sum() * cell_km2 for k in range(1, 17)] for y in YEARS}, index=NAMES)
with pd.ExcelWriter(os.path.join(OUT, 'LCZv3_areas_transitions.xlsx')) as xw:
    areas.round(2).to_excel(xw, sheet_name='areas_km2')
    for a, b in ((2014, 2018), (2018, 2024), (2014, 2024)):
        m = (lcz[a] > 0) & (lcz[b] > 0)
        ct = pd.crosstab(pd.Categorical(lcz[a][m], range(1, 17)), pd.Categorical(lcz[b][m], range(1, 17)),
                         dropna=False) * cell_km2
        ct.index = NAMES; ct.columns = NAMES
        ct.round(2).to_excel(xw, sheet_name=f'km2_{a}_{b}')
        (ct.div(ct.sum(axis=1), axis=0) * 100).round(1).to_excel(xw, sheet_name=f'rowpct_{a}_{b}')
areas.round(2).to_csv(os.path.join(OUT, 'LCZv3_areas_km2.csv'))

# ---------- 3. Delta-LST by trajectory --------------------------------------------------------
def traj(a, b):
    if a == 0 or b == 0: return None
    if a == b: return 'Stable'
    if a in NATURAL and b not in NATURAL: return 'Urban Expansion'
    if a not in NATURAL and b not in NATURAL: return 'Urban Densification'
    if a not in NATURAL and b in NATURAL: return 'Apparent vegetation-transition'
    return 'Other Transitions'
pts['trajectory'] = [traj(a, b) for a, b in zip(plab[2014], plab[2024])]
ok = (pts.LST_2014 > 0) & (pts.LST_2024 > 0) & pts.trajectory.notna()
df = pd.DataFrame({'trajectory': pts.trajectory, 'dLST': pts.LST_2024 - pts.LST_2014,
                   'dNDVI': pts.NDVI_2024 - pts.NDVI_2014, 'dNDBI': pts.NDBI_2024 - pts.NDBI_2014,
                   'dPop': pts.PD_2024 - pts.PD_2014, 'dVNL': pts.NTL_2024 - pts.NTL_2014})[ok]
a13 = df.groupby('trajectory').agg(n=('dLST', 'size'), dLST=('dLST', 'mean'), dNDVI=('dNDVI', 'mean'),
                                   dNDBI=('dNDBI', 'mean'), dPop=('dPop', 'mean'), dVNL=('dVNL', 'mean'))
Hk = kruskal(*[df.loc[df.trajectory == k, 'dLST'] for k in a13.index])
a13['KW_H'] = Hk.statistic; a13['KW_p'] = Hk.pvalue; a13['epsilon2'] = Hk.statistic / (len(df) - 1)
a13.round(4).to_csv(os.path.join(OUT, 'TableA13_trajectories_LCZv3.csv'))
# 7_F specific: LST of 7_F pixels that became LCZ 3 / 3_7 vs stayed 7_F (sample points)
f7 = pd.DataFrame({'a': plab[2014], 'b': plab[2024], 'd': pts.LST_2024 - pts.LST_2014})[ok]
f7 = f7[f7.a == 16].groupby('b').d.agg(['size', 'mean']); f7.index = [NAMES[i - 1] for i in f7.index]
f7.round(3).to_csv(os.path.join(OUT, 'LCZ7F_2014_fate_dLST.csv'))

# ---------- 4. Cluster LCZ and built-form shares (500 m) ------------------------------------
yy, xx = np.mgrid[-17:18, -17:18]; disk = (xx ** 2 + yy ** 2) * 900 <= 500 ** 2
# river = largest connected LCZ G patch of the 2024 map; centre = Place de l'Independance
lab, _ = ndimage.label(lcz[2024] == 15); river = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
dist_river = ndimage.distance_transform_edt(~river) * 30.0
cx, cy = to_utm.transform(-7.9994, 12.6392)
def cluster_lcz(df, y):
    x, yv = to_utm.transform(df.LONGNUM.values, df.LATNUM.values)
    r, c = rowcol(TR, x, yv)
    out = []
    for ri, ci in zip(r, c):
        r0, r1, c0, c1 = ri - 17, ri + 18, ci - 17, ci + 18
        win = np.zeros((35, 35), 'uint8')
        rs, re, cs, ce = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
        if rs < re and cs < ce: win[rs - r0:re - r0, cs - c0:ce - c0] = lcz[y][rs:re, cs:ce]
        v = win[disk & (win > 0)]
        if len(v) == 0: out.append(dict(LCZv3_500=None)); continue
        cnt = np.bincount(v, minlength=17)
        out.append(dict(LCZv3_500=NAMES[cnt.argmax() - 1], sh_compact=(cnt[1] + cnt[2]) / len(v),
                        sh_7F=cnt[16] / len(v), sh_open=(cnt[5] + cnt[7]) / len(v),
                        sh_natural=cnt[9:16].sum() / len(v)))
    o = pd.DataFrame(out, index=df.index)
    rr, cc = np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)
    o['dist_river_km'] = dist_river[rr, cc] / 1000; o['dist_centre_km'] = np.hypot(x - cx, yv - cy) / 1000
    return pd.concat([df, o], axis=1)

e = cluster_lcz(pd.read_csv(C18), 2018); d = cluster_lcz(pd.read_csv(C24), 2024)
CFG = {'2018': dict(df=e, h='LST_500', s='SVI_500', chvi='CHVI_500',
                    X={'NDVI': 'NDVI_500', 'NDBI': 'NDBI_500', 'MNDWI': 'MNDWI_500', 'PD': 'PD_500'}),
       '2024': dict(df=d, h='LST_500m', s='SVI_500m', chvi='CHVI_500m',
                    X={'NDVI': 'NDVI_500m', 'NDBI': 'NDBI_500m', 'MNDWI': 'MNDWI_2024', 'PD': 'PD_2024'})}
for c in CFG.values():
    c['X'].update({'Dist_river': 'dist_river_km', 'Dist_centre': 'dist_centre_km',
                   'Share_compact_3_37': 'sh_compact', 'Share_7F': 'sh_7F'})

# ---------- 5. CHVI by LCZ ---------------------------------------------------------------------
rows = []
for y, c in CFG.items():
    df_ = c['df']; rng = np.random.default_rng(42)
    for k, g in df_.groupby('LCZv3_500'):
        x = g[c['chvi']].to_numpy()
        bs = [rng.choice(x, len(x)).mean() for _ in range(2000)] if len(x) > 1 else [np.nan]
        rows.append(dict(year=y, LCZ=k, n=len(x), LST=g[c['h']].mean(), SVI=g[c['s']].mean(),
                         CHVI=x.mean(), CI_lo=np.nanpercentile(bs, 2.5), CI_hi=np.nanpercentile(bs, 97.5)))
chvi_lcz = pd.DataFrame(rows).sort_values(['year', 'CHVI'], ascending=[True, False])
chvi_lcz.round(4).to_csv(os.path.join(OUT, 'CHVI_by_LCZv3_500m.csv'), index=False)

# ---------- 6. Q3: concentration index and decomposition ---------------------------------------
def frank(s): r = s.rank(method='average'); return ((r - 0.5) / len(s)).values
def GC(v, R): return 2 * np.cov(v, R, bias=True)[0, 1]
def decomp(df_, c):
    R = frank(df_[c['s']]); h = df_[c['h']].values; Xn = list(c['X'])
    m = sm.OLS(h, sm.add_constant(df_[[c['X'][k] for k in Xn]].values)).fit()
    out = {'GC_LST': GC(h, R)}
    for k, bk in zip(Xn, m.params[1:]): out[k] = bk * GC(df_[c['X'][k]].values, R)
    out['Residual'] = GC(m.resid, R); out['R2'] = m.rsquared
    return out
res, reg = {}, []
for y, c in CFG.items():
    df_ = c['df'].dropna(subset=[c['h'], c['s']] + list(c['X'].values())).reset_index(drop=True)
    pt = decomp(df_, c); rng = np.random.default_rng(42)
    B = pd.DataFrame([decomp(df_.iloc[rng.integers(0, len(df_), len(df_))].reset_index(drop=True), c)
                      for _ in range(2000)])
    t = pd.DataFrame({'estimate': pd.Series(pt), 'lo': B.quantile(0.025), 'hi': B.quantile(0.975)})
    t['share_%'] = 100 * t.estimate / pt['GC_LST']; t.loc[['GC_LST', 'R2'], 'share_%'] = np.nan
    t['n'] = len(df_); res[y] = t
    Xv = df_[list(c['X'].values())].copy(); Xv.columns = list(c['X'])
    Xs = (Xv - Xv.mean()) / Xv.std()
    m = sm.OLS(df_[c['chvi']].values, sm.add_constant(Xs)).fit(cov_type='HC3')
    ci = m.conf_int()
    for k in Xs.columns:
        reg.append(dict(year=y, var=k, beta_std=m.params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1], p=m.pvalues[k]))
    reg.append(dict(year=y, var='R2_adj', beta_std=m.rsquared_adj)); reg.append(dict(year=y, var='n', beta_std=len(df_)))
pd.concat(res, names=['year', 'component']).round(4).to_csv(os.path.join(OUT, 'Q3_concentration_decomposition_LCZv3.csv'))
pd.DataFrame(reg).round(4).to_csv(os.path.join(OUT, 'Q3_CHVI_regression_LCZv3.csv'), index=False)
# grouped contributions (land cover, location, urban form, population density), used in Table A.16
GROUPS = {'Land cover (NDVI, NDBI, MNDWI)': ['NDVI', 'NDBI', 'MNDWI'], 'Location (distance to Niger, to centre)': ['Dist_river', 'Dist_centre'],
          'Urban form (LCZ 3+3_7 share, LCZ 7_F share)': ['Share_compact_3_37', 'Share_7F'], 'Population density': ['PD']}
def gdec(df_, c):
    o = decomp(df_, c); r = {'GC_LST': o['GC_LST']}
    for g, ks in GROUPS.items(): r[g] = sum(o[k] for k in ks)
    r['Residual'] = o['Residual']; r['R2'] = o['R2']; return r
gres = {}
for y, c in CFG.items():
    df_ = c['df'].dropna(subset=[c['h'], c['s']] + list(c['X'].values())).reset_index(drop=True)
    pt = gdec(df_, c); rng = np.random.default_rng(42)
    B = pd.DataFrame([gdec(df_.iloc[rng.integers(0, len(df_), len(df_))].reset_index(drop=True), c) for _ in range(2000)])
    t = pd.DataFrame({'estimate': pd.Series(pt), 'lo': B.quantile(0.025), 'hi': B.quantile(0.975)})
    t['share_%'] = 100 * t.estimate / pt['GC_LST']; t.loc[['GC_LST', 'R2'], 'share_%'] = np.nan
    t['P_same_sign'] = [(np.sign(B[k]) == np.sign(pt['GC_LST'])).mean() if k not in ('GC_LST', 'R2') else np.nan for k in t.index]
    t['n'] = len(df_); gres[y] = t
pd.concat(gres, names=['year', 'component']).round(4).to_csv(os.path.join(OUT, 'Q3_concentration_decomposition_grouped_LCZv3.csv'))
# cluster tables with v3 LCZ are NOT written: they hold displaced DHS coordinates.
print('done')
