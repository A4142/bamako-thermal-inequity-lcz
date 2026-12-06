"""Fig. 16 and Fig. A.3 (c, d) in the authors' map style (north-up, WGS84). Inputs: final v3 LCZ 2024 map ($BAMAKO_LCZ,
default results/lcz_v3), interpolated CHVI/SVI surfaces ($BAMAKO_RASTERS, default results/rasters), Mali adm3 boundaries
($BAMAKO_DATA). Output folder: $BAMAKO_OUT. Also imported by fig07_lcz_maps_v3.py and suhii_maps.py."""
import numpy as np, rasterio, geopandas as gpd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
from matplotlib import font_manager as fm
from rasterio.warp import calculate_default_transform, reproject, Resampling
from PIL import Image
for f in ('LiberationSerif-Bold.ttf', 'LiberationSerif-Regular.ttf'):
    try: fm.fontManager.addfont('/usr/share/fonts/truetype/liberation/' + f)
    except Exception: pass
plt.rcParams['font.family'] = ['Liberation Serif', 'DejaVu Serif']

import os
OUT = os.environ.get('BAMAKO_OUT', '.')
D = os.environ.get('BAMAKO_RASTERS', os.path.join('results', 'rasters')) + '/'  # CHVI/SVI surfaces (script 11)
LCZD = os.environ.get('BAMAKO_LCZ', os.path.join('results', 'lcz_v3')) + '/'  # final v3 LCZ maps (script 13)
ADM = os.path.join(os.environ.get('BAMAKO_DATA', 'data'), 'mli_admbnda_adm3_1m_gov_20211110b.shp')  # OCHA COD-AB Mali adm3
X0, X1, Y0, Y1 = -8.122, -7.868, 12.478, 12.728
adm = gpd.read_file(ADM).to_crs(4326).cx[X0:X1, Y0:Y1]

def to4326(path, categorical=False):
    with rasterio.open(path) as s:
        a = s.read(1).astype('float32'); nd = s.nodata
        if nd is not None: a[a == nd] = np.nan
        if categorical: a[a == 0] = np.nan
        tr, w, h = calculate_default_transform(s.crs, 'EPSG:4326', s.width, s.height, *s.bounds)
        out = np.full((h, w), np.nan, 'float32')
        reproject(a, out, src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs='EPSG:4326',
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
    ext = (tr.c, tr.c + tr.a * w, tr.f + tr.e * h, tr.f)
    return out, ext

def dms(v, ns):
    v = abs(v); d = int(v); m = int(round((v - d) * 60))
    if m == 60: d, m = d + 1, 0
    h = ('N' if ns else 'W')
    return f"{d}°{m}'{h}" if m else f"{d}°{h}"

LABEL_SHIFT = {'Commune III': (-0.012, 0.004), 'Commune II': (0.008, -0.004), 'Sangarébougou': (-0.03, 0.006), 'Moribabougou': (0.004, -0.006)}
def basemap(ax, fs=7.5, compass=True, scalebar=True, frame_ticks=True):
    adm.boundary.plot(ax=ax, color='#7f7f7f', lw=0.9)
    for _, r in adm.iterrows():
        from shapely.geometry import box as sbox
        q = r.geometry.intersection(sbox(X0 + 0.012, Y0 + 0.012, X1 - 0.012, Y1 - 0.012))
        if q.is_empty or q.area < 2e-4: continue
        p = q.representative_point(); x, y = p.x, p.y
        dx, dy = LABEL_SHIFT.get(r.admin3Name, (0, 0)); x += dx; y += dy
        name = r.admin3Name.replace(' Camp', '\nCamp').replace(' Droit', '\nDroit')
        ax.text(x, y, name, ha='center', va='center', fontsize=fs, weight='bold', color='#222222', linespacing=0.95)
    ax.set_xlabel(''); ax.set_ylabel('')
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect(1 / np.cos(np.radians(12.6)))
    xt = [-8 - 5/60, -8.0, -7 - 55/60]; yt = [12.5, 12 + 35/60, 12 + 40/60]
    ax.set_xticks(xt); ax.set_xticklabels([dms(v, False) for v in xt], fontsize=fs + 3)
    ax.set_yticks(yt); ax.set_yticklabels([dms(v, True) for v in yt], fontsize=fs + 3, rotation=90, va='center')
    ax.tick_params(top=True, labeltop=True, right=True, labelright=True, length=3, direction='out')
    for lab in ax.get_yticklabels(which='both'): lab.set_rotation(90)
    ax.yaxis.set_tick_params(labelrotation=90)
    for sp in ax.spines.values(): sp.set_color('#444444'); sp.set_linewidth(0.8)
    if compass:
        cx, cy, r = X1 - 0.03, Y0 + 0.045, 0.016
        for ang in range(0, 360, 45):
            a = np.radians(ang); L = r if ang % 90 == 0 else r * 0.6
            for s in (-1, 1):
                ax.add_patch(Polygon([(cx, cy), (cx + L * np.sin(a), cy + L * np.cos(a)),
                                      (cx + 0.18 * r * np.sin(a + s * np.pi / 2), cy + 0.18 * r * np.cos(a + s * np.pi / 2))],
                                     closed=True, fc='black' if s > 0 else 'white', ec='black', lw=0.5, zorder=6))
        ax.add_patch(Circle((cx, cy), r * 0.55, fc='none', ec='black', lw=0.8, zorder=6))
        for t, dx, dy in (('N', 0, 1.35), ('S', 0, -1.35), ('E', 1.3, 0), ('W', -1.3, 0)):
            ax.text(cx + dx * r, cy + dy * r, t, ha='center', va='center', fontsize=fs + 2, weight='bold', zorder=7)
    if scalebar:
        km = 1 / (111.32 * np.cos(np.radians(12.6)))
        x, y, h = X0 + 0.012, Y0 + 0.022, 0.004
        for i in range(2):
            ax.add_patch(Rectangle((x + i * 3 * km, y), 3 * km, h, fc='black' if i == 0 else 'white', ec='black', lw=0.8, zorder=6))
        for i, t in enumerate(('0', '3', '6')):
            ax.text(x + i * 3 * km, y - 0.006, t, ha='center', va='top', fontsize=fs, zorder=7)
        ax.text(x + 6 * km + 0.004, y + h / 2, 'Kms', va='center', fontsize=fs + 1, weight='bold', zorder=7)

LCZ_STYLE = [  # code, label, colour (user's legend colours; others WUDAPT)
    (1, 'LCZ 3', '#ff0000'), (2, 'LCZ 3$_7$', '#ff7f00'), (6, 'LCZ 7', '#cddc00'), (7, 'LCZ 9', '#f9c6b4'),
    (10, 'LCZ B', '#00aa00'), (12, 'LCZ D', '#b9db79'), (13, 'LCZ E', '#8c8c8c'), (14, 'LCZ F', '#fbf3b0'),
    (15, 'LCZ G', '#6a6aff'), (3, 'LCZ 5', '#ff6600'), (4, 'LCZ 5$_6$', '#ffa060'), (5, 'LCZ 6', '#ff9955'),
    (8, 'LCZ 10', '#555555'), (9, 'LCZ A', '#006a00'), (11, 'LCZ C', '#648525'), (16, 'LCZ 7$_F$', '#c8a165')]

def lcz_rgba(a):
    rgba = np.zeros(a.shape + (4,))
    for c, _, col in LCZ_STYLE:
        rgba[a == c] = matplotlib.colors.to_rgba(col)
    return rgba

CHVI_CMAP = LinearSegmentedColormap.from_list('chvi', ['#3d9ad1', '#f3ef8d', '#e8402a'])
SVI_CMAP = LinearSegmentedColormap.from_list('svi', ['#f21d1d', '#f7c21e', '#e9f21a', '#1fe33a'])
CLS_COLS = ['#2c6fb0', '#3d9ad1', '#7fb3c6', '#b3cfa3', '#e0ec8a', '#f7df81', '#f6ad56', '#f07a3a', '#e8302a']
CLS_LABS = ['<0.0', '0.0–0.1', '0.1–0.2', '0.2–0.3', '0.3–0.4', '0.4–0.5', '0.5–0.6', '0.6–0.7', '>0.7']

def title_box(fig, x, y, w, h, text, fc, ec):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                                      transform=fig.transFigure, fc=fc, ec=ec, lw=1.2))
    fig.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=15, weight='bold', linespacing=1.15)

def fig16(out):
    lcz, el = to4326(LCZD + 'Bamako_LCZv3_2024_final_r5_bclean_commongrid.tif', categorical=True)
    chvi, ec = to4326(D + 'CHVI_2024_500m_interp.tif'); svi, es = to4326(D + 'SVI_2024_500m_interp.tif')
    fig = plt.figure(figsize=(13.6, 6.6))
    cols = [('#bdd7ee', '#5b9bd5', 'LCZ Susceptible\n(Potential Thermal Exposure)'),
            ('#c5e0b4', '#70ad47', 'Composite Heat\nVulnerability Index (CHVI)'),
            ('#f8cbad', '#ed7d31', 'Potential Influencing Factors\n(Socioeconomic Disadvantage)')]
    xs = [0.008, 0.345, 0.682]; W = 0.31
    axs = []
    for i, (fc, ecol, t) in enumerate(cols):
        title_box(fig, xs[i], 0.875, W, 0.115, t, fc, ecol)
        fig.patches.append(Rectangle((xs[i], 0.155), W, 0.705, transform=fig.transFigure, fc='none', ec=ecol, lw=1, ls=(0, (4, 3))))
        axs.append(fig.add_axes([xs[i] + 0.03, 0.2, W - 0.06, 0.62]))
    axs[0].imshow(lcz_rgba(lcz), extent=el, interpolation='nearest', zorder=1)
    axs[0].set_facecolor('white')
    im1 = axs[1].imshow(chvi, extent=ec, cmap=CHVI_CMAP, vmin=np.nanmin(chvi), vmax=np.nanmax(chvi), interpolation='bilinear')
    im2 = axs[2].imshow(svi, extent=es, cmap=SVI_CMAP, vmin=np.nanmin(svi), vmax=np.nanmax(svi), interpolation='bilinear')
    for a in axs: basemap(a)
    # arrows between panels
    for x, col, d in ((0.3295, '#2e75b6', 1), (0.6705, '#548235', -1)):
        fig.patches.append(matplotlib.patches.FancyArrow(x - d * 0.009, 0.52, d * 0.012, 0, width=0.018, head_width=0.04,
                           head_length=0.008, transform=fig.transFigure, fc=col, ec=col))
    # LCZ legend (classes present in the 2024 map with >= 1 km2)
    with rasterio.open(LCZD + 'Bamako_LCZv3_2024_final_r5_bclean_commongrid.tif') as s30:
        km2 = np.bincount(s30.read(1).ravel(), minlength=17) * 30 * 30 / 1e6
    keep = [s for s in LCZ_STYLE if km2[s[0]] >= 1]
    for k, (c, l, col) in enumerate(keep):
        cx = 0.012 + (k % 5) * 0.064; cy = 0.112 - (k // 5) * 0.046
        fig.patches.append(Rectangle((cx, cy), 0.018, 0.03, transform=fig.transFigure, fc=col, ec='#666666', lw=0.4))
        fig.text(cx + 0.022, cy + 0.015, l, va='center', fontsize=10.5, weight='bold')
    for im, x0, v in ((im1, 0.35, chvi), (im2, 0.69, svi)):
        cax = fig.add_axes([x0, 0.11, 0.295, 0.025]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.set_ticks([]); cb.outline.set_linewidth(0.4)
        fig.text(x0, 0.075, f'{np.nanmin(v):.2f}', fontsize=12, weight='bold', va='center')
        fig.text(x0 + 0.295, 0.075, f'{np.nanmax(v):.2f}', fontsize=12, weight='bold', va='center', ha='right')
    fig.savefig(out, dpi=200, facecolor='white')

def figA3_bottom(out, width_px, height_px):
    fig = plt.figure(figsize=(width_px / 100, height_px / 100))
    for i, y in enumerate((2018, 2024)):
        cls, e = to4326(D + f'CHVI_{y}_500m_classes.tif', categorical=True)
        ax = fig.add_axes([0.045 + i * 0.5, 0.215, 0.43, 0.72])
        ax.imshow(cls, extent=e, cmap=ListedColormap(CLS_COLS), norm=BoundaryNorm(np.arange(0.5, 10.5), 9), interpolation='nearest')
        basemap(ax, fs=7)
        ax.text(X0 + 0.004, Y1 - 0.004, '(c)' if i == 0 else '(d)', ha='left', va='top', fontsize=14, weight='bold',
                bbox=dict(fc='white', ec='#444444', lw=0.8, pad=2.5), zorder=8)
    for k, (col, lab) in enumerate(zip(CLS_COLS, CLS_LABS)):
        cx = 0.005 + (k % 7) * 0.143; cy = 0.1 - (k // 7) * 0.085
        fig.patches.append(Rectangle((cx, cy), 0.06, 0.05, transform=fig.transFigure, fc=col, ec='none'))
        fig.text(cx + 0.065, cy + 0.025, lab, va='center', fontsize=11, weight='bold')
    fig.savefig(out, dpi=100, facecolor='white')

if __name__ == '__main__':
    fig16(os.path.join(OUT, 'Fig16_LCZ_CHVI_SVI_2024_v3.png'))
    top = Image.open(os.path.join(os.environ.get('BAMAKO_DATA', 'data'), 'FigA3_panels_ab.png')).convert('RGB')  # author's LST panels (a, b)
    W, H = top.size
    figA3_bottom(os.path.join(OUT, '_a3_bottom.png'), W, 560)
    b = Image.open(os.path.join(OUT, '_a3_bottom.png')).convert('RGB')
    out = Image.new('RGB', (W, 385 + b.size[1]), 'white'); out.paste(top.crop((0, 0, W, 385)), (0, 0)); out.paste(b, (0, 385))
    out.save(os.path.join(OUT, 'FigA3_LST_CHVI.png'))
