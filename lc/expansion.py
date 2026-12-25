#!/usr/bin/env python3
"""The rectangle linked-cluster expansion of PathTube-LC.

For a target of N = Lx * Ly sites and a window R, let S_R(t) = |R| m_R(t) be the window's extensive staggered magnetization (m_R: per
site, local eps). The weight of R is the Moebius sum over its sub-rectangles R_delta that lack the outermost row or column on each
edge marked by delta in {0, 1}^4,
    w_R(t) = sum_delta (-1)^{|delta|} S_{R_delta}(t),
and the target value is M_s(t) = (1 / N) sum_R w_R(t) over the rectangles R kept by the order. Over all rectangles the sum telescopes
to S of the whole lattice (gate G-LC1); truncated at the largest windows that still hold the light cone it converges in time.

lc() takes the window values by class (clusters.canon), so a window run stands for every window of its class; values missing from
the mapping come from a caller-supplied fallback (the exact windows in lc/assemble.py) and are counted."""
import os, sys
import numpy as np
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lc.clusters import rects, run_key, canon

TS = np.round(0.02 * np.arange(61), 4)          # output grid: t = 0, 0.02, ..., 1.2 (the exact windows' grid)

# orders: which rectangles (a x b) enter the sum. "<=4x4" is the order of the paper's curves; "4x4+5w15" adds the 5-wide windows
# of at most 15 sites (1x5, 2x5, 3x5, exactly solvable), "<=4x5" adds the 4x5 windows (every rectangle of the 5x5 target but itself).
# The difference between two consecutive orders is the truncation check.
ORDERS = {"<=2x2": lambda a, b: a <= 2 and b <= 2,
          "<=3x3": lambda a, b: a <= 3 and b <= 3,
          "<=4x4,ab<=12": lambda a, b: a <= 4 and b <= 4 and a * b <= 12,
          "<=4x4": lambda a, b: a <= 4 and b <= 4,
          "4x4+5w15": lambda a, b: a <= 5 and b <= 5 and (max(a, b) <= 4 or a * b <= 15),
          "<=4x5": lambda a, b: a <= 5 and b <= 5 and a * b <= 20}
AMAX = {"<=2x2": 2, "<=3x3": 3, "<=4x4,ab<=12": 4, "<=4x4": 4, "4x4+5w15": 5, "<=4x5": 5}   # largest side each order can contain


def grid(ts):
    """time keys of a series, rounded to 4 decimals (the common key of every window series)"""
    return {round(float(t), 4) for t in ts}


def terms(Lx, Ly, keep, amax=4, hole=None):
    """the Moebius terms [(sign, run key)] of the target, one per (kept rectangle R, delta) with a non-empty R_delta, in the order of
    the sum (rects() order, then delta = (left, right, bottom, top) in binary order)"""
    out = []
    for R in rects(Lx, Ly, amax, amax):
        x0, a, y0, b = R
        if not keep(a, b): continue
        for dxl in (0, 1):
            for dxr in (0, 1):
                for dyl in (0, 1):
                    for dyr in (0, 1):
                        a2, b2 = a - dxl - dxr, b - dyl - dyr
                        if a2 < 1 or b2 < 1: continue
                        out.append(((-1) ** (dxl + dxr + dyl + dyr), run_key(Lx, Ly, (x0 + dxl, a2, y0 + dyl, b2), hole)))
    return out


def lc(windows, Lx, Ly, keep, amax=None, fallback=None, out_grid=TS, hole=None):
    """M_s(t) of the Lx x Ly target from window values.
    windows:  {class key (canon(a, b, h)): {t: m_R(t) per site}}
    keep:     order filter keep(a, b) (ORDERS); amax: largest side considered (default max(Lx, Ly): keep alone decides; a smaller
              value gives the same terms in the same order whenever it is >= AMAX[order])
    fallback: fallback(run key) -> {t: m_R per site} for a class missing from windows, or raises KeyError; None: missing is an error
    Returns (ts, M_s(ts), fallback classes). ts = the times every window series and out_grid share."""
    fb = set()
    amax = max(Lx, Ly) if amax is None else amax

    def val(k):
        r = canon(k)
        if r in windows: return windows[r]
        if fallback is None: raise KeyError(f"no window value for class {r} (run {k})")
        fb.add(r)
        return fallback(k)
    T = terms(Lx, Ly, keep, amax, hole)
    vals = {k: val(k) for _, k in T}
    ts = sorted(set.intersection(*[grid(v) for v in vals.values()]) & grid(out_grid))
    tot = np.array([sum(s * vals[k][t] * k[0] * k[1] for s, k in T) for t in ts]) / (Lx * Ly)
    return np.array(ts), tot, fb


def net_coefficients(Lx, Ly, keep, amax=None, hole=None):
    """{class key: net coefficient c} with M_s = sum_class c * m_class, c = sum over terms of sign * |R_delta| / N. An error e in a
    window's per-site value moves M_s by c * e."""
    c = {}
    for s, k in terms(Lx, Ly, keep, max(Lx, Ly) if amax is None else amax, hole):
        r = canon(k)
        c[r] = c.get(r, 0) + s * k[0] * k[1]
    N = Lx * Ly
    return {r: v / N for r, v in c.items() if v != 0}


if __name__ == "__main__":
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for o in ("<=4x4", "<=4x5"):
        nc = net_coefficients(L, L, ORDERS[o], AMAX[o])
        big = {r: v for r, v in nc.items() if r[0] * r[1] >= 16}
        print(f"{L}x{L} {o}: {len(nc)} classes with a non-zero net coefficient; windows of >= 16 sites: "
              + ", ".join(f"{r}: {v:.3f}" for r, v in sorted(big.items())))
