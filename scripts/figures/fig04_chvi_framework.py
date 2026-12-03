"""Fig. 4: CHVI framework (SVI = mean of three normalized components; TSI; CHVI = (SVI + TSI)/2)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf')
plt.rcParams['font.family'] = 'Liberation Serif'; plt.rcParams['font.weight'] = 'bold'
W, H = 17.81, 7.49
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
navy = '#1F3864'
def panel(x0, y0, x1, y1, fc, ec):
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc=fc, ec=ec, lw=2.5, ls=(0, (4, 3))))
def box(cx, cy, w, h, t, fs=15):
    ax.add_patch(Rectangle((cx-w/2, cy-h/2), w, h, fc='white', ec=navy, lw=2))
    ax.text(cx, cy, t, ha='center', va='center', fontsize=fs, weight='bold', linespacing=1.25)
def arr(p):
    for a, b in zip(p[:-2], p[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color='k', lw=1.4)
    ax.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle='-|>', mutation_scale=14, color='k', lw=1.4, shrinkA=0, shrinkB=0))
panel(0.08, 0.06, 6.62, 7.4, '#FAE3D7', '#C55A11'); panel(6.92, 1.55, 11.08, 4.72, '#FFF2CC', '#7F6000'); panel(11.38, 0.06, 17.72, 7.4, '#E2EFDA', '#375623')
def side(c, top, labs, widths, mid, out):
    box(c, 6.85, 3.6, 0.95, top, 19)
    xs = [c-2.07, c, c+2.1]
    for x, l, w in zip(xs, labs, widths): box(x, 5.55, w, 0.95, l, 14)
    ax.plot([xs[0], xs[2]], [6.15, 6.15], color='k', lw=1.4)
    for x in xs: arr([(x, 6.15), (x, 6.03)])
    ax.plot([c, c], [6.37, 6.15], color='k', lw=1.4)
    box(c, 4.0, 2.6, 0.95, 'Min–Max\nNormalization (each)', 15)
    for x in xs: arr([(x, 5.07), (x, 4.75), (c+(x-c)*0.35, 4.75), (c+(x-c)*0.35, 4.48)])
    box(c, 2.65, 2.9, 0.95, mid, 15); arr([(c, 3.52), (c, 3.13)])
    box(c, 1.0, 2.6, 1.0, out, 15); arr([(c, 2.17), (c, 1.5)])
side(3.15, 'DHS Socioeconomic\nData', ['Wealth Deprivation\n(inverted wealth)', 'Age\nVulnerability', 'Housing Deprivation\n(Electricity, Flooring)'],
     [1.9, 1.75, 2.15], 'Mean of the three\nnormalized components', 'Socioeconomic\nVulnerability Index (SVI)')
side(14.6, 'Environmental Data', ['LST', 'NDBI', 'NDVI'], [1.75, 1.75, 1.75], 'LST + NDBI − NDVI,\nmin–max rescaled', 'Thermal Stress\nIndex (TSI)')
box(9.0, 3.85, 3.5, 0.95, 'Equal weighting\n(SVI + TSI) / 2', 16)
box(9.0, 2.3, 3.5, 1.0, 'Composite Heat\nVulnerability Index (CHVI)', 16)
arr([(9.0, 3.37), (9.0, 2.8)])
arr([(4.45, 1.0), (5.9, 1.0), (5.9, 3.85), (7.25, 3.85)])
arr([(13.3, 1.0), (12.1, 1.0), (12.1, 3.85), (10.75, 3.85)])
fig.savefig('Fig04_CHVI_framework.png', dpi=150)
