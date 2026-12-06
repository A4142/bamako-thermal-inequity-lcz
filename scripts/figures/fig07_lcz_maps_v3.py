"""Fig. 7: final v3 LCZ maps 2014, 2018, 2024 (same map style as Fig. 16).
Reads results/lcz_v3/ (or $BAMAKO_LCZ) and the Mali admin-3 boundaries in $BAMAKO_DATA; writes to $BAMAKO_OUT."""
import os, sys
sys.argv = ['x']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maps_userstyle.py')).read().split("if __name__ == '__main__':")[0])
ORDER = [1, 2, 3, 4, 5, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15]
fig = plt.figure(figsize=(15, 6.6)); km2 = np.zeros(17)
for i, y in enumerate((2014, 2018, 2024)):
    f = LCZD + f'Bamako_LCZv3_{y}_final_r5_bclean_commongrid.tif'
    with rasterio.open(f) as s: km2 = np.maximum(km2, np.bincount(s.read(1).ravel(), minlength=17) * 900 / 1e6)
    a, e = to4326(f, categorical=True)
    ax = fig.add_axes([0.03 + i * 0.325, 0.24, 0.29, 0.7]); ax.imshow(lcz_rgba(a), extent=e, interpolation='nearest'); basemap(ax, fs=7)
    ax.text(X0 + 0.004, Y1 - 0.004, 'abc'[i] + f') {y}', ha='left', va='top', fontsize=14, weight='bold',
            bbox=dict(fc='white', ec='#444444', lw=0.8, pad=2.5), zorder=8)
keep = sorted([s for s in LCZ_STYLE if km2[s[0]] >= 0.5], key=lambda s: ORDER.index(s[0]))
for k, (c, l, col) in enumerate(keep):
    cx = 0.03 + (k % 8) * 0.12; cy = 0.11 - (k // 8) * 0.065
    fig.patches.append(Rectangle((cx, cy), 0.025, 0.045, transform=fig.transFigure, fc=col, ec='#666666', lw=0.4))
    fig.text(cx + 0.03, cy + 0.022, l, va='center', fontsize=12, weight='bold')
fig.savefig(os.path.join(OUT, 'Fig7_LCZ_maps_v3.png'), dpi=200, facecolor='white')
