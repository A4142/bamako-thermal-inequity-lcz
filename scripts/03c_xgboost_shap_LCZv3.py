"""
03c_xgboost_shap_LCZv3.py  (03b run on sample points labelled with the v3 LCZ maps; input may be a .pkl)
03b_xgboost_shap_validated.py
Revision of 03_xgboost_shap_spatial.py addressing reviewer comments:
  * every model whose SHAP values are interpreted is validated (global annual model AND class-specific models);
  * fold-level results are exported, with sample sizes, folds and explicit aggregation rules;
  * a training-fold-mean baseline is evaluated on exactly the same folds;
  * no scaling and no feature selection are applied (tree ensembles are invariant to monotone scaling);
    the predictor set and hyperparameters are fixed a priori, so no information from held-out folds is used;
  * XGBoost regularisation is reported explicitly (reg_alpha = 0, reg_lambda = 1: library defaults).
Usage: python 03b_xgboost_shap_validated.py <Rands.xls> <output_dir>
"""
import sys, json, time
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import xgboost as xgb

def tree_shap(model, X):
    # exact TreeSHAP via XGBoost's native implementation (pred_contribs); last column = bias
    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]

IN, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
YEARS = ['2014', '2018', '2024']
DRIVERS = ['NDVI', 'MNDWI', 'Albedo', 'Slope', 'Dist_Water', 'NDBI', 'PD', 'Ta', 'NTL', 'Wind']
XGB = dict(n_estimators=100, max_depth=5, learning_rate=0.05, reg_alpha=0.0, reg_lambda=1.0,
           random_state=42, n_jobs=-1)
K_RANDOM, K_SPATIAL, MIN_CLASS, MIN_BLOCK, SEED = 5, 5, 30, 30, 42
MAPPING_2014 = {1: 'LCZ10', 3: 'LCZ3', 4: 'LCZ37', 5: 'LCZ5', 6: 'LCZ56', 7: 'LCZ6', 8: 'LCZ7', 9: 'LCZ9', 10: 'LCZA',
                11: 'LCZB', 12: 'LCZC', 13: 'LCZD', 14: 'LCZE', 15: 'LCZF', 16: 'LCZG'}
MAPPING_1824 = {1: 'LCZ10', 4: 'LCZ3', 5: 'LCZ37', 6: 'LCZ5', 7: 'LCZ56', 8: 'LCZ6', 9: 'LCZ7', 10: 'LCZ9', 11: 'LCZA',
                12: 'LCZB', 13: 'LCZC', 14: 'LCZD', 15: 'LCZE', 16: 'LCZF', 17: 'LCZG'}

def lcz_label(v, mapping):
    try: return mapping.get(int(float(v)))
    except Exception:
        s = str(v).upper().replace('.0', '')
        return s if s.startswith('LCZ') else None

def blocks_of(coords, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(coords)
    lab = km.labels_
    if np.bincount(lab).min() >= MIN_BLOCK: return lab, 'KMeans'
    xe = np.linspace(coords[:, 0].min(), coords[:, 0].max(), k + 1); ye = np.linspace(coords[:, 1].min(), coords[:, 1].max(), k + 1)
    xb = np.clip(np.digitize(coords[:, 0], xe[1:-1]), 0, k - 1); yb = np.clip(np.digitize(coords[:, 1], ye[1:-1]), 0, k - 1)
    return xb * k + yb, 'grid'

def evaluate(X, y, coords, tag):
    """Return fold-level rows for random and spatial CV, XGBoost and training-mean baseline."""
    rows = []; oof = {'random': np.full(len(y), np.nan), 'spatial': np.full(len(y), np.nan)}
    splits = {'random': list(KFold(K_RANDOM, shuffle=True, random_state=SEED).split(X))}
    lab, method = blocks_of(coords, K_SPATIAL)
    splits['spatial'] = [(np.where(lab != b)[0], np.where(lab == b)[0]) for b in np.unique(lab) if (lab == b).sum() >= MIN_BLOCK]
    for scheme, sp in splits.items():
        for f, (tr, te) in enumerate(sp, 1):
            m = XGBRegressor(**XGB).fit(X[tr], y[tr]); p = m.predict(X[te]); oof[scheme][te] = p
            base = np.full(len(te), y[tr].mean())
            rows.append(dict(**tag, scheme=scheme, block_method=method if scheme == 'spatial' else 'KFold(shuffle)',
                             fold=f, n_train=len(tr), n_test=len(te),
                             R2=r2_score(y[te], p), RMSE=float(np.sqrt(mean_squared_error(y[te], p))), MAE=mean_absolute_error(y[te], p),
                             R2_baseline=r2_score(y[te], base), RMSE_baseline=float(np.sqrt(mean_squared_error(y[te], base)))))
    pooled = {}
    for scheme in oof:
        ok = ~np.isnan(oof[scheme])
        if ok.sum() < 2:
            pooled[scheme] = dict(R2_pooled=np.nan, RMSE_pooled=np.nan, n_pooled=0); continue
        pooled[scheme] = dict(R2_pooled=r2_score(y[ok], oof[scheme][ok]), RMSE_pooled=float(np.sqrt(mean_squared_error(y[ok], oof[scheme][ok]))), n_pooled=int(ok.sum()))
    return rows, pooled

t0 = time.time()
df = pd.read_pickle(IN) if str(IN).endswith('.pkl') else pd.read_excel(IN, engine='xlrd'); df.columns = df.columns.str.strip()
for yr in YEARS:
    df[f'LCZ_{yr}'] = df[f'LCZ_{yr}'].map(lambda v: lcz_label(v, MAPPING_2014 if yr == '2014' else MAPPING_1824))
fold_rows, summ_rows, shap_rows = [], [], []
for yr in YEARS:
    lst = f'LST_{yr}'; lcz = f'LCZ_{yr}'
    Xc = [f'{v}_{yr}' for v in DRIVERS if f'{v}_{yr}' in df.columns]
    names = [c.replace(f'_{yr}', '') for c in Xc]
    d = df[Xc + [lst, lcz, 'POINT_X', 'POINT_Y']].dropna()
    # same eligibility rule as the class-specific analysis (classes with n >= 30) -> identical sample for global and class models
    counts = d[lcz].value_counts(); d = d[d[lcz].isin(counts[counts >= MIN_CLASS].index)].reset_index(drop=True)
    X, y, C = d[Xc].to_numpy(), d[lst].to_numpy(), d[['POINT_X', 'POINT_Y']].to_numpy()
    # ---------- global annual model (the model used for global SHAP) ----------
    r, pooled = evaluate(X, y, C, dict(Year=yr, Model='Global', LCZ='All', N=len(y)))
    fold_rows += r
    gm = XGBRegressor(**XGB).fit(X, y)
    sv = tree_shap(gm, X)
    for j, nme in enumerate(names): shap_rows.append(dict(Year=yr, Model='Global', LCZ='All', N=len(y), Driver=nme, Mean_abs_SHAP=float(np.abs(sv[:, j]).mean())))
    for scheme in ('random', 'spatial'):
        fr = pd.DataFrame([x for x in r if x['scheme'] == scheme])
        summ_rows.append(dict(Year=yr, Model='Global', LCZ='All', N=len(y), scheme=scheme, n_folds=len(fr),
                              R2_fold_mean=fr.R2.mean(), R2_fold_sd=fr.R2.std(ddof=1), RMSE_fold_mean=fr.RMSE.mean(),
                              R2_baseline_fold_mean=fr.R2_baseline.mean(), **pooled[scheme]))
    # ---------- class-specific models ----------
    for cls in sorted(d[lcz].unique()):
        s = d[d[lcz] == cls]
        Xs, ys, Cs = s[Xc].to_numpy(), s[lst].to_numpy(), s[['POINT_X', 'POINT_Y']].to_numpy()
        r, pooled = evaluate(Xs, ys, Cs, dict(Year=yr, Model='Class', LCZ=cls, N=len(ys)))
        fold_rows += r
        cm = XGBRegressor(**XGB).fit(Xs, ys); svc = tree_shap(cm, Xs)
        for j, nme in enumerate(names): shap_rows.append(dict(Year=yr, Model='Class', LCZ=cls, N=len(ys), Driver=nme, Mean_abs_SHAP=float(np.abs(svc[:, j]).mean())))
        for scheme in ('random', 'spatial'):
            fr = pd.DataFrame([x for x in r if x['scheme'] == scheme])
            if len(fr) < 2:
                summ_rows.append(dict(Year=yr, Model='Class', LCZ=cls, N=len(ys), scheme=scheme, n_folds=len(fr), note='fewer than 2 spatial blocks with >= 30 samples: not evaluable')); continue
            summ_rows.append(dict(Year=yr, Model='Class', LCZ=cls, N=len(ys), scheme=scheme, n_folds=len(fr),
                                  R2_fold_mean=fr.R2.mean(), R2_fold_sd=fr.R2.std(ddof=1) if len(fr) > 1 else np.nan, RMSE_fold_mean=fr.RMSE.mean(),
                                  R2_baseline_fold_mean=fr.R2_baseline.mean(), **pooled[scheme]))
    print(yr, 'done', round(time.time() - t0), 's', flush=True)

folds = pd.DataFrame(fold_rows); summ = pd.DataFrame(summ_rows); shp = pd.DataFrame(shap_rows)
cls = summ[summ.Model == 'Class']
agg = []
for (yr, sch), g in cls.dropna(subset=['R2_fold_mean']).groupby(['Year', 'scheme']):
    agg.append(dict(Year=yr, scheme=sch, n_classes=len(g), N_total=int(g.N.sum()),
                    R2_unweighted_mean_of_classes=g.R2_fold_mean.mean(),
                    R2_N_weighted_mean_of_classes=np.average(g.R2_fold_mean, weights=g.N),
                    R2_median_of_classes=g.R2_fold_mean.median()))
agg = pd.DataFrame(agg)
cfg = pd.DataFrame([dict(item=k, value=str(v)) for k, v in dict(
    drivers=DRIVERS, xgb_params=XGB, random_cv=f'KFold k={K_RANDOM}, shuffle, seed {SEED}',
    spatial_cv=f'KMeans k={K_SPATIAL} on POINT_X/POINT_Y (grid fallback if a block < {MIN_BLOCK}); blocks < {MIN_BLOCK} skipped',
    eligibility=f'classes with n >= {MIN_CLASS} complete cases; global model uses the union of eligible classes',
    baseline='training-fold mean of LST, evaluated on the same test folds',
    preprocessing='none (no scaling, no feature selection); hyperparameters fixed a priori, not tuned',
    pooled_metrics='R2/RMSE computed on concatenated out-of-fold predictions',
    fold_mean='arithmetic mean of fold-level metrics').items()])
with pd.ExcelWriter(OUT / 'XGBoost_validation_revised.xlsx') as w:
    summ.to_excel(w, 'Summary_by_model', index=False); folds.to_excel(w, 'Fold_level', index=False)
    agg.to_excel(w, 'Class_aggregation_rules', index=False); shp.to_excel(w, 'SHAP_mean_abs', index=False)
    cfg.to_excel(w, 'Configuration', index=False)
print(summ[summ.Model == 'Global'].round(3).to_string()); print(agg.round(3).to_string())
print('total', round(time.time() - t0), 's')
