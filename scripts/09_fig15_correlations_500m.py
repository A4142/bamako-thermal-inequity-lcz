"""Fig. 15: Pearson correlation matrices of thermal and socio-economic indicators (500 m buffers),
2018 and 2024. Run from the folder holding the DHS cluster tables (not redistributed)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'Liberation Serif','font.size':11})
e=pd.read_csv('Cluster_Vulnerability_Results.csv'); d=pd.read_csv('Cluster_Vulnerability_Results_2024.csv')
names=['LST','NDVI','NDBI','Wealth','Age vulnerability','Housing deprivation','SVI','TSI','CHVI']
C={'2018':e[['LST_500','NDVI_500','NDBI_500','Wealth_Index','Age_Vulnerability_Pct','Housing_Deprivation_Index','SVI_500','TSI_500','CHVI_500']].corr().to_numpy(),
   '2024':d[['LST_500m','NDVI_500m','NDBI_500m','Wealth_Index','Age_Vulnerability_Pct','Housing_Deprivation_Index','SVI_500m','TSI_500m','CHVI_500m']].corr().to_numpy()}
cmap=plt.get_cmap('RdBu_r'); W=[1.6,0.62,0.66,0.66,0.78,1.55,1.68,0.6,0.6,0.66]
fig,axs=plt.subplots(2,1,figsize=(11,8.6))
for ax,(y,M),p in zip(axs,C.items(),'ab'):
    x0=[0]+list(np.cumsum(W)); n=len(names); H=0.42
    for j in range(n+1):
        ax.add_patch(Rectangle((x0[j],0),W[j],H,fc='#1F3A5F',ec='none'))
        ax.text(x0[j]+(0.06 if j==0 else W[j]/2),H/2,'Variable' if j==0 else names[j-1],ha='left' if j==0 else 'center',va='center',color='white',fontweight='bold',fontsize=11)
    for i in range(n):
        yy=H+i*H
        ax.text(0.06,yy+H/2,names[i],va='center',fontsize=11)
        for j in range(n):
            v=M[i,j]; ax.add_patch(Rectangle((x0[j+1],yy),W[j+1],H,fc=cmap((v+1)/2),ec='none'))
            ax.text(x0[j+1]+W[j+1]/2,yy+H/2,f'{v:.2f}',ha='center',va='center',fontsize=10.5,color='white' if abs(v)>0.75 else 'black')
    ax.set_xlim(0,x0[-1]); ax.set_ylim(H*(n+1),0); ax.axis('off')
    ax.set_title(f'({p}) {y}  (500 m buffers, n = {55 if y=="2018" else 68} DHS clusters)',loc='left',fontweight='bold',fontsize=12)
fig.tight_layout(h_pad=1.5)
for ext in ('png','tiff'): fig.savefig(f'Fig15_correlation_500m.{ext}',dpi=450)
fig.savefig('Fig15_correlation_500m.pdf')
