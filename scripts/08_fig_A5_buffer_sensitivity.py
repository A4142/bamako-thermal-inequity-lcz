"""Fig. A.5: CHVI buffer-radius sensitivity, re-assigned vs fixed 500 m membership (reads res.pkl from script 06)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'Liberation Serif','font.size':10,'mathtext.fontset':'stix'})
res=pd.read_pickle('res.pkl')
cmap=plt.get_cmap('Greens'); vmin,vmax=0.1,0.85
def lab(k): return {'LCZ37':'LCZ 3$_7$','LCZ7F':'LCZ 7$_F$'}.get(k,k.replace('LCZ','LCZ '))
ORDER=['LCZ7F','LCZF','LCZE','LCZ3','LCZ37','LCZ6','LCZ9','LCZD','LCZB','LCZG']
RAD=[250,500,1000,1500,2000]
fig,axs=plt.subplots(2,2,figsize=(11,8.6),gridspec_kw=dict(hspace=0.35,wspace=0.42))
out=[]
for row,y in enumerate(('2018','2024')):
    s=res[y]['sens']
    for col,(mode,title) in enumerate((('reassigned','dominant LCZ re-assigned at each radius'),('fixed500','cluster membership fixed at 500 m'))):
        ax=axs[row,col]
        nkey,mkey=('n_reassigned','mean_reassigned') if mode=='reassigned' else ('n_fixed500','mean_fixed500')
        classes=[k for k in ORDER if (s[(s.LCZ==k)][nkey]>0).any()]
        nr=len(classes)
        for i,k in enumerate(classes):
            for j,r in enumerate(RAD):
                q=s[(s.radius==r)&(s.LCZ==k)]
                n=int(q[nkey].iloc[0]) if len(q) else 0; m=q[mkey].iloc[0] if len(q) else np.nan
                out.append(dict(year=y,membership=mode,LCZ=k,radius_m=r,n_clusters=n,mean_CHVI=None if n==0 else round(float(m),4)))
                if n==0:
                    ax.add_patch(Rectangle((j,i),1,1,fc='white',ec='#e3e3e3',lw=0.6)); ax.text(j+.5,i+.5,'—',ha='center',va='center',color='#aaa'); continue
                c=cmap((m-vmin)/(vmax-vmin)); ax.add_patch(Rectangle((j,i),1,1,fc=c,ec='white',lw=1.2))
                tc='white' if (m-vmin)/(vmax-vmin)>0.62 else '#1a1a1a'
                ax.text(j+.5,i+.42,f'{m:.2f}',ha='center',va='center',fontsize=10.5,color=tc,fontweight='bold' if r==500 else 'normal')
                ax.text(j+.5,i+.75,f'n = {n}',ha='center',va='center',fontsize=7.8,color=tc)
        # summary rows
        ch=s.groupby('radius')['clusters_changing_LCZ_vs_500'].first(); va=s.groupby('radius')['valid_clusters'].first(); tot=s.total_clusters.iloc[0]
        for j,r in enumerate(RAD):
            ax.text(j+.5,nr+.35,f'{int(ch[r])}' if mode=='reassigned' else '0',ha='center',va='center',fontsize=9)
            ax.text(j+.5,nr+.85,f'{int(va[r])}/{tot}',ha='center',va='center',fontsize=9)
        ax.text(-0.08,nr+.35,'Re-assigned vs 500 m',ha='right',va='center',fontsize=8.5,style='italic')
        ax.text(-0.08,nr+.85,'Valid clusters',ha='right',va='center',fontsize=8.5,style='italic')
        ax.plot([0,5],[nr+0.05,nr+0.05],color='#999',lw=0.8)
        ax.add_patch(Rectangle((1,0),1,nr,fill=False,ec='#1F3A5F',lw=2.0))
        ax.set_xlim(0,5); ax.set_ylim(8.1,-0.05); ax.set_aspect(0.62,adjustable='box', anchor='N')
        ax.set_xticks(np.arange(5)+.5); ax.set_xticklabels([f'{r} m' for r in RAD]); ax.xaxis.tick_top(); ax.tick_params(length=0)
        ax.set_yticks(np.arange(nr)+.5); ax.set_yticklabels([lab(k) for k in classes] if col==0 else [lab(k) for k in classes])
        for sp in ax.spines.values(): sp.set_visible(False)
        p='abcd'[row*2+col]
        ax.set_title(f'({p}) {y} — {title}',loc='left',fontweight='bold',fontsize=10.5,pad=22)
fig.subplots_adjust(left=0.13,right=0.985,top=0.92,bottom=0.03)
for ext in ('png','tiff'): fig.savefig(f'Fig_A5_CHVI_buffer_sensitivity_2018_2024.{ext}',dpi=450)
fig.savefig('Fig_A5_CHVI_buffer_sensitivity_2018_2024.pdf')
pd.DataFrame(out).to_csv('FigA5_data.csv',index=False)
