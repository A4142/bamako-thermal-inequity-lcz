"""Fig. 12 (classed) and Fig. A.1 (continuous) SUHII maps = LST - median LST of LCZ D."""
import sys
sys.argv=['x']
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maps_userstyle.py')).read().split("if __name__ == '__main__':")[0])
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
# Reference = median LST of the LCZ D cells of the final v3 map of the same year (30 m LST resampled to the LCZ grid)
from rasterio.warp import reproject as _rp, Resampling as _Rs
def lczD_median(y):
    with rasterio.open(LCZD + f'Bamako_LCZv3_{y}_final_r5_bclean_commongrid.tif') as l:
        lz, tr, crs = l.read(1), l.transform, l.crs
    with rasterio.open(os.path.join(os.environ.get('BAMAKO_DATA', 'data'), f'Bamako_LST_{y}_30m_UTM29N.tif')) as s_:
        g = np.full(lz.shape, np.nan, 'float32')
        _rp(s_.read(1).astype('float32'), g, src_transform=s_.transform, src_crs=s_.crs, src_nodata=s_.nodata,
            dst_transform=tr, dst_crs=crs, dst_nodata=np.nan, resampling=_Rs.nearest)
    return float(np.nanmedian(g[lz == 12]))
REF = {y: round(lczD_median(y), 2) for y in (2014, 2018, 2024)}
print('LCZ D reference medians (degC):', REF)
def suhii(y):
    a,e=to4326(os.path.join(os.environ.get('BAMAKO_DATA', 'data'), f'Bamako_LST_{y}_30m_UTM29N.tif'))
    return a-REF[y],e
S={y:suhii(y) for y in (2014,2018,2024)}
for y,(a,e) in S.items(): print(y,np.nanpercentile(a,[1,50,99]).round(2))
BR=[-99,-12,-8,-4.47,-2,0,2,5,9,99]
COL=['#4b1f8f','#1f3c99','#4a90d9','#5fd3c4','#7ed321','#f7b733','#f08a24','#e2231a','#8b0000']
LAB=['Extremely low (< −12)','Very low (−12 to −8)','Low (−8 to −4.47)','Moderate low (−4.47 to −2)','Moderate (−2 to 0)','Moderate high (0 to 2)','High (2 to 5)','Very high (5 to 9)','Extreme high (> 9)']
def three(out, classed):
    fig=plt.figure(figsize=(15,6.4))
    for i,y in enumerate((2014,2018,2024)):
        ax=fig.add_axes([0.03+i*0.325,0.25,0.29,0.7]); a,e=S[y]
        if classed: im=ax.imshow(a,extent=e,cmap=ListedColormap(COL),norm=BoundaryNorm(BR,9),interpolation='nearest')
        else: im=ax.imshow(a,extent=e,cmap=LinearSegmentedColormap.from_list('s',['#2c7bb6','#abd9e9','#ffffbf','#fdae61','#d7191c']),vmin=-10,vmax=10,interpolation='nearest')
        basemap(ax,fs=7)
        ax.text(X0+0.004,Y1-0.004,'abc'[i]+')',ha='left',va='top',fontsize=14,weight='bold',bbox=dict(fc='white',ec='#444444',lw=0.8,pad=2.5),zorder=8)
    if classed:
        for k,(c,l) in enumerate(zip(COL,LAB)):
            cx=0.03+(k%5)*0.195; cy=0.13-(k//5)*0.07
            fig.patches.append(Rectangle((cx,cy),0.03,0.045,transform=fig.transFigure,fc=c,ec='none'))
            fig.text(cx+0.035,cy+0.022,l+' °C',va='center',fontsize=12,weight='bold')
    else:
        cax=fig.add_axes([0.3,0.12,0.4,0.035]); cb=fig.colorbar(im,cax=cax,orientation='horizontal',extend='both')
        cb.set_label('SUHII (°C), LST − median LST of LCZ D',fontsize=12,weight='bold'); cb.ax.tick_params(labelsize=11)
    fig.savefig(out,dpi=200,facecolor='white')
three(os.path.join(OUT, 'Fig12_SUHII_classes_v3.png'),True)
three(os.path.join(OUT, 'FigA1_SUHII_continuous_v3.png'),False)
