"""Majority filter and boundary cleaning shared by scripts 10 and 13."""
import numpy as np
from scipy.signal import fftconvolve


def majority(a, rad):
    """Circular focal majority; nodata (0) ignored; ties keep the class reached first."""
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    k = (xx ** 2 + yy ** 2 <= rad ** 2).astype(float)
    out, best = a.copy(), np.zeros(a.shape)
    for c in np.unique(a[a > 0]):
        cnt = fftconvolve((a == c).astype(float), k, mode='same')
        m = cnt > best + 0.5
        out[m] = c
        best = np.maximum(best, cnt)
    out[a == 0] = 0
    return out


def boundary_clean(a):
    """One-cell two-way expand-shrink, priority to classes with larger total area."""
    codes = [c for c in np.unique(a[a > 0])]
    area = {c: np.sum(a == c) for c in codes}
    rank = np.zeros(a.max() + 1, int)
    for i, c in enumerate(sorted(codes, key=lambda c: -area[c])):
        rank[c] = len(codes) - i
    inv = np.where(rank > 0, len(codes) + 1 - rank, 0)

    def expand(x, rk):
        out = x.copy()
        best = np.where(x > 0, rk[x], 0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                s = np.roll(np.roll(x, dy, 0), dx, 1)
                rs = np.where(s > 0, rk[s], 0)
                m = (rs > best) & (x > 0)
                out[m] = s[m]
                best = np.maximum(best, np.where(x > 0, rs, 0))
        return out

    b = expand(expand(a, rank), inv)
    b = expand(expand(b, inv), rank)
    b[a == 0] = 0
    return b
