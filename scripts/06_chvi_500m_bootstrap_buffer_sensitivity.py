"""CHVI by LCZ (500 m primary specification): bootstrap 95% CIs (2,000 resamples, seed 42),
weight sensitivity (equal, TSI-/SVI-dominant, PCA) and buffer-radius sensitivity (250-2,000 m).
Tables A.7, Figs A.2 and A.5. Run from the folder holding the two DHS cluster tables
(Cluster_Vulnerability_Results.csv = 2018, Cluster_Vulnerability_Results_2024.csv = 2024;
not redistributed). Writes res.pkl, used by scripts 07 and 08."""
import pandas as pd, numpy as np, json
from scipy import stats
d=pd.read_csv('Cluster_Vulnerability_Results_2024.csv'); e=pd.read_csv('Cluster_Vulnerability_Results.csv')
Y={'2018':dict(df=e,R=['250','500','1000','1500','2000']),'2024':dict(df=d,R=['250m','500m','1000m','1500m','2000m'])}
def boot(df,l,v):
    rng=np.random.default_rng(42); out={}
    for k in sorted(df[l].unique()):
        x=df.loc[df[l]==k,v].to_numpy()
        if len(x)<2: out[k]=(np.nan,np.nan,np.nan); continue
        m=np.array([rng.choice(x,len(x),replace=True).mean() for _ in range(2000)])
        out[k]=(np.percentile(m,2.5),np.percentile(m,97.5),m.std(ddof=1))
    return out
def rel(n): return 'Singleton' if n==1 else 'Low' if n<5 else 'Moderate' if n<15 else 'High'
res={}
for y,c in Y.items():
    df=c['df'].copy(); r5=c['R'][1]
    lcz,lst,svi,tsi,chvi=f'LCZ_{r5}',f'LST_{r5}',f'SVI_{r5}',f'TSI_{r5}',f'CHVI_{r5}'
    g=df.groupby(lcz).agg(n=(chvi,'size'),LST=(lst,'mean'),SVI=(svi,'mean'),TSI=(tsi,'mean'),CHVI=(chvi,'mean'))
    b=boot(df,lcz,chvi)
    g['lo']=[b[k][0] for k in g.index]; g['hi']=[b[k][1] for k in g.index]; g['se']=[b[k][2] for k in g.index]
    g['rel']=[rel(n) for n in g.n]
    W={'Equal':(0.5,0.5),'TSI_dominant':(0.3,0.7),'SVI_dominant':(0.7,0.3)}
    # PCA weights on standardized SVI,TSI
    Z=df[[svi,tsi]].apply(lambda s:(s-s.mean())/s.std()); ev,evec=np.linalg.eigh(np.cov(Z.T)); v=np.abs(evec[:,-1]); v=v/v.sum()
    W['PCA']=(v[0],v[1])
    for k,(ws,wt) in W.items(): df['w_'+k]=ws*df[svi]+wt*df[tsi]; g['w_'+k]=df.groupby(lcz)['w_'+k].mean()
    for k in W: g['rank_'+k]=g['w_'+k].rank(ascending=False).astype(int)
    rho={k:stats.spearmanr(g['w_Equal'],g['w_'+k]) for k in W}
    g=g.sort_values('CHVI',ascending=False)
    # correlations
    def fisher(a,b_):
        r=np.corrcoef(a,b_)[0,1]; n=len(a); z=np.arctanh(r); s=1/np.sqrt(n-3); return r,np.tanh(z-1.96*s),np.tanh(z+1.96*s),n
    cor={'CHVI_LST':fisher(df[chvi],df[lst]),'LST_SVI':fisher(df[lst],df[svi])}
    # radius sensitivity
    rows=[]
    for r in c['R']:
        changed=(df[f'LCZ_{r}']!=df[lcz]).sum()
        valid=df[[f'LCZ_{r}',f'CHVI_{r}']].notna().all(axis=1).sum()
        for k in sorted(set(df[f'LCZ_{r}'])|set(df[lcz])):
            m_re=df.loc[df[f'LCZ_{r}']==k,f'CHVI_{r}']; m_fx=df.loc[df[lcz]==k,f'CHVI_{r}']
            rows.append(dict(year=y,radius=int(r.rstrip('m')),LCZ=k,n_reassigned=len(m_re),mean_reassigned=m_re.mean() if len(m_re) else np.nan,
                n_fixed500=len(m_fx),mean_fixed500=m_fx.mean() if len(m_fx) else np.nan,clusters_changing_LCZ_vs_500=changed,valid_clusters=valid,total_clusters=len(df)))
    res[y]=dict(g=g,rho=rho,cor=cor,W=W,sens=pd.DataFrame(rows))
    print('=====',y); print(g[['n','LST','SVI','TSI','CHVI','lo','hi','rel']].round(3).to_string())
    print(g[['w_Equal','w_TSI_dominant','w_SVI_dominant','w_PCA','rank_Equal','rank_TSI_dominant','rank_SVI_dominant','rank_PCA']].round(3).to_string())
    print('PCA w',np.round(W['PCA'],3),'rho',{k:(round(v.statistic,3),round(v.pvalue,4)) for k,v in rho.items()})
    print('cor',{k:tuple(round(x,2) for x in v[:3])+(v[3],) for k,v in cor.items()})
    s=pd.DataFrame(rows); print(s.groupby('radius')[['clusters_changing_LCZ_vs_500','valid_clusters']].first().to_string())
pd.to_pickle(res,'res.pkl')
