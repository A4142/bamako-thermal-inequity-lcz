"""Fig. A.2: CHVI bootstrap CIs and weight sensitivity by LCZ (reads res.pkl from script 06)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Liberation Serif','font.size':11,'mathtext.fontset':'stix'})
res=pd.read_pickle('res.pkl')
def lab(k): s=k.replace('LCZ','LCZ '); return {'LCZ37':'LCZ 3$_7$','LCZ7F':'LCZ 7$_F$','LCZ56':'LCZ 5$_6$'}.get(k,s)
fig,axs=plt.subplots(2,2,figsize=(10,8.0))
C={'Equal':('#1f77d4','o'),'TSI_dominant':('#f26b2a','^'),'SVI_dominant':('#10b38a','s'),'PCA':('#f0a30a','D')}
for row,(y,pa,pb) in enumerate((('2018','(a)','(b)'),('2024','(c)','(d)'))):
    g=res[y]['g']; n=len(g); ys=np.arange(n)[::-1]
    a=axs[row,0]
    for yy,(k,r) in zip(ys,g.iterrows()):
        if r.n>1:
            a.errorbar(r.CHVI,yy,xerr=[[r.CHVI-r.lo],[r.hi-r.CHVI]],fmt='o',color='#1f77d4',capsize=4,lw=2,ms=7)
            a.text(0.985,yy,f"{r.CHVI:.2f}  [{r.lo:.2f}; {r.hi:.2f}]   n = {int(r.n)}",va='center',fontsize=9.5,transform=a.get_yaxis_transform())
        else:
            a.plot(r.CHVI,yy,'o',mfc='white',mec='grey',mew=2,ms=9)
            a.text(0.985,yy,f"{r.CHVI:.2f}   n = 1 (no CI)",va='center',fontsize=9.5,color='grey',transform=a.get_yaxis_transform())
    a.set_yticks(ys); a.set_yticklabels([lab(k) for k in g.index],fontsize=12)
    a.set_xlim(0.15,1.0); a.set_xticks([0.2,0.4,0.6,0.8]); a.grid(axis='x',color='#ddd'); a.set_ylim(-0.6,n-0.4)
    a.set_xlabel('Mean CHVI (bootstrap 95% CI)'); a.set_title(f'{pa} {y} — bootstrap 95% CI',loc='left',fontweight='bold')
    for s in ('top','right'): a.spines[s].set_visible(False)
    b=axs[row,1]
    for yy,(k,r) in zip(ys,g.iterrows()):
        for j,(sc,(col,mk)) in enumerate(C.items()):
            off=[0.12,0.06,-0.06,-0.12][j]
            b.plot(r['w_'+sc],yy+off,mk,color=col,ms=7 if mk!='D' else 8,mfc='white' if sc=='PCA' else col,mew=1.6)
        b.text(1.02,yy,f"{int(r.rank_Equal)}/{int(r.rank_TSI_dominant)}/{int(r.rank_SVI_dominant)}/{int(r.rank_PCA)}",va='center',fontsize=9.5,transform=b.get_yaxis_transform())
    b.text(1.02,n-0.45,'Rank E/T/S/P',fontsize=9,color='grey',transform=b.get_yaxis_transform())
    rho=res[y]['rho']
    def f(k):
        v=rho[k]; return f"{v.statistic:.2f}" if v.statistic>0.999 else (f"{v.statistic:.2f} (p < 0.001)" if v.pvalue<0.001 else f"{v.statistic:.2f} (p = {v.pvalue:.3f})")
    b.text(0.97,0.04,f"Spearman ρ vs. Equal (n = {n}):\nTSI-dom. {f('TSI_dominant')}\nSVI-dom. {f('SVI_dominant')}\nPCA {f('PCA')}",transform=b.transAxes,va="bottom",ha="right",fontsize=9.5)
    b.set_yticks([]); b.set_xlim(0.1,0.95); b.set_xticks([0.2,0.4,0.6,0.8]); b.grid(axis='x',color='#ddd'); b.set_ylim(-0.6,n-0.4)
    b.set_xlabel('Mean CHVI under alternative weights ($w_{SVI}/w_{TSI}$)'); b.set_title(f'{pb} {y} — weighting scenarios',loc='left',fontweight='bold')
    for s in ('top','right'): b.spines[s].set_visible(False)
h=[Line2D([],[],ls='',marker=m,color=c,mfc='white' if k=='PCA' else c,mew=1.6,ms=7,label=l) for (k,(c,m)),l in zip(C.items(),['Equal (0.5/0.5)','TSI-dominant (0.3/0.7)','SVI-dominant (0.7/0.3)','PCA-derived (≈0.5/0.5)'])]
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,fontsize=10)
fig.tight_layout(rect=(0,0.04,0.97,1)); 
for ext in ('png','tiff'): fig.savefig(f'Fig_A2_CHVI_sensitivity_2018_2024.{ext}',dpi=450 if ext=='png' else 450)
fig.savefig('Fig_A2_CHVI_sensitivity_2018_2024.pdf')
