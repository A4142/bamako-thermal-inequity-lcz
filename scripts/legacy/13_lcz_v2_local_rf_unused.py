"""
13_lcz_v2_classify.py
=====================
LCZ classification v2 (revision 2, December 2026).

Training and validation areas are 150 m x 150 m sites (5 x 5 cells of the study grid)
interpreted independently for each year on contemporaneous Esri World Imagery Wayback
scenes (sites_<year>_labelled.csv: site, row, col, role, lab). Validation sites lie inside
76 reserved 1.5 km neighbourhoods; training sites lie outside them and their 150 m buffer.
Sites labelled X (heterogeneous) or NA (no imagery) are not used.

Features: Landsat 8/9 C2 L2 seasonal median composites exported from Google Earth Engine
on the study grid (Bamako_stack_<year>_dry.tif: SR B2-B7, NDVI, NDBI, MNDWI, BSI, ST;
Bamako_stack_<year>_wet.tif: same without ST).

Classifier: random forest (scikit-learn, 500 trees, balanced class weights, seed 42),
fitted on all cells of the training sites. Accuracy: confusion matrix of the validation
cells (unfiltered map), overall accuracy, kappa, PA/UA/F1 per class; also by site (majority
label of its 25 cells). Post-processing as in script 10: circular majority filter r = 5,
one-cell two-way boundary cleaning.

Usage: python 13_lcz_v2_classify.py <year> <sites_csv> <stack_dir> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, cohen_kappa_score
sys.path.insert(0, str(Path(__file__).parent))
from lcz_filters import majority, boundary_clean

Y = int(sys.argv[1]); SITES = Path(sys.argv[2]); STK = Path(sys.argv[3]); OUT = Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ['3', '37', '5', '56', '6', '7F', '9', '10', 'A', 'B', 'C', 'D', 'E', 'F', 'G', '2']
CODE = {k: i + 1 for i, k in enumerate(ORDER)}

with rasterio.open(STK / f'Bamako_stack_{Y}_dry.tif') as r:
    dry = r.read().astype('float32'); prof = r.profile
with rasterio.open(STK / f'Bamako_stack_{Y}_wet.tif') as r:
    wet = r.read().astype('float32')
X = np.concatenate([dry, wet]); nb, H, W = X.shape
X[X == -32768] = np.nan
for b in range(nb):                                  # rare masked cells: band median
    m = np.isnan(X[b]); X[b][m] = np.nanmedian(X[b])
# spatial context (WUDAPT-style multi-scale): focal mean over 3x3 and 7x7 cells and focal SD over 5x5
from scipy.ndimage import uniform_filter
ctx = []
for b in range(nb):
    ctx += [uniform_filter(X[b], 3), uniform_filter(X[b], 7),
            np.sqrt(np.maximum(uniform_filter(X[b] ** 2, 5) - uniform_filter(X[b], 5) ** 2, 0))]
X = np.concatenate([X, np.stack(ctx)]); nb = X.shape[0]
F = X.reshape(nb, -1).T

s = pd.read_csv(SITES, keep_default_na=False, dtype={'lab': str})
s = s[s.lab.isin(ORDER)].copy()
def cells(df):
    rr, cc, yy, ss = [], [], [], []
    for t in df.itertuples():
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r_, c_ = t.row + dr, t.col + dc
                if 0 <= r_ < H and 0 <= c_ < W:
                    rr.append(r_); cc.append(c_); yy.append(CODE[t.lab]); ss.append(t.site)
    return np.array(rr), np.array(cc), np.array(yy), np.array(ss)
tr, va = s[s.role == 'train'], s[s.role == 'val']
r0, c0, y0, _ = cells(tr); r1, c1, y1, s1 = cells(va)
rf = RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=42, n_jobs=-1,
                            min_samples_leaf=1, max_features='sqrt')
rf.fit(F[r0 * W + c0], y0)
pred = rf.predict(F).reshape(H, W).astype('uint8')

labels = sorted(set(y0) | set(y1)); names = [ORDER[k - 1] for k in labels]
p1 = pred[r1, c1]
cm = confusion_matrix(y1, p1, labels=labels)
oa = np.trace(cm) / cm.sum(); kap = cohen_kappa_score(y1, p1)
pa = np.divide(np.diag(cm), cm.sum(1), out=np.full(len(labels), np.nan), where=cm.sum(1) > 0)
ua = np.divide(np.diag(cm), cm.sum(0), out=np.full(len(labels), np.nan), where=cm.sum(0) > 0)
f1 = 2 * pa * ua / (pa + ua)
acc = pd.DataFrame({'class': ['LCZ ' + n for n in names], 'n_val_cells': cm.sum(1),
                    'n_val_sites': [int((va.lab == n).sum()) for n in names],
                    'n_train_sites': [int((tr.lab == n).sum()) for n in names],
                    'PA': pa * 100, 'UA': ua * 100, 'F1': f1 * 100}).round(1)
# site-level (majority of the 25 cells)
vs = pd.DataFrame({'site': s1, 'y': y1, 'p': p1}).groupby('site').agg(y=('y', 'first'), p=('p', lambda v: np.bincount(v).argmax()))
site_oa = (vs.y == vs.p).mean()
FIL = majority(pred, 5); FIN = boundary_clean(FIL)
prof.update(count=1, dtype='uint8', nodata=0, compress='lzw')
for nm, a in (('unfiltered', pred), ('final_r5_bclean', FIN)):
    with rasterio.open(OUT / f'Bamako_LCZv2_{Y}_{nm}.tif', 'w', **prof) as d:
        d.write(a, 1)
pa_km2 = abs(prof['transform'].a * prof['transform'].e) / 1e6
areas = pd.Series({('LCZ ' + n): float((FIN == CODE[n]).sum() * pa_km2) for n in ORDER}).round(2)
imp = pd.Series(rf.feature_importances_, index=[f'b{i}' for i in range(nb)]).round(4)
with pd.ExcelWriter(OUT / f'LCZv2_{Y}_accuracy.xlsx') as xw:
    acc.to_excel(xw, 'accuracy', index=False)
    pd.DataFrame(cm, index=['LCZ ' + n for n in names], columns=['LCZ ' + n for n in names]).to_excel(xw, 'confusion_cells')
    areas.to_frame('km2').to_excel(xw, 'areas_final')
json.dump(dict(year=Y, OA=round(oa * 100, 2), kappa=round(kap, 3), site_OA=round(site_oa * 100, 1),
               n_train_sites=len(tr), n_val_sites=len(va), n_val_cells=int(cm.sum()), codes=CODE),
          open(OUT / f'LCZv2_{Y}_summary.json', 'w'), indent=1)
print(f'{Y}: OA {oa*100:.2f}%  kappa {kap:.3f}  site-OA {site_oa*100:.1f}%  train {len(tr)}  val {len(va)} sites')
print(acc.to_string(index=False)); print(areas[areas > 0].to_string())
