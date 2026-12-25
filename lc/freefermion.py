#!/usr/bin/env python3
"""Free-fermion (U = 0) reference of PathTube-LC: the one-body propagator of an open rectangle, exact at U = 0 for any size.
Used by the gates only (lc/tests/gate_u0.py): window values for every class, the exact target, and nlce(), an independent site-based
implementation of the expansion (it works with the target's own sites, eps and occupations instead of run keys and classes).
Hopping -1 on nearest-neighbour bonds, open edges; Neel (eps = (-1)^(x + y), up on eps > 0) with the hole at (Lx // 2, Ly // 2).
M_s per site = (1 / n) sum_i eps_i (n_i,up - n_i,dn); at U = 0 each spin evolves alone: n(t) = |G(t)|^2 n(0), G = exp(-i h t)."""
import itertools
import numpy as np


def lattice_h(Lx, Ly):
    """one-body hopping matrix of the open Lx x Ly lattice, site y * Lx + x"""
    n = Lx * Ly; h = np.zeros((n, n))
    for y in range(Ly):
        for x in range(Lx):
            i = y * Lx + x
            if x + 1 < Lx: h[i, i + 1] = h[i + 1, i] = -1
            if y + 1 < Ly: h[i, i + Lx] = h[i + Lx, i] = -1
    return h


def init(Lx, Ly, hole=None):
    """target initial state: up, dn occupation arrays and eps; hole at site index `hole` (default (Lx // 2, Ly // 2))"""
    eps = np.array([(-1) ** (x + y) for y in range(Ly) for x in range(Lx)])
    hole = (Ly // 2) * Lx + Lx // 2 if hole is None else hole
    up = np.array([1.0 if eps[i] > 0 and i != hole else 0.0 for i in range(Lx * Ly)])
    dn = np.array([1.0 if eps[i] < 0 and i != hole else 0.0 for i in range(Lx * Ly)])
    return up, dn, eps


def site_ms(Lx, Ly, x0, y0, a, b, up, dn, eps, Lx_full, ts):
    """window = rectangle [x0, x0 + a) x [y0, y0 + b) of a lattice of width Lx_full, evolved alone from the occupations up, dn;
    returns {site index in the full lattice: array over ts of eps_i (n_up - n_dn)}"""
    sites = [(y0 + yy) * Lx_full + (x0 + xx) for yy in range(b) for xx in range(a)]
    h = lattice_h(a, b); u0 = up[sites]; d0 = dn[sites]; out = {s: np.zeros(len(ts)) for s in sites}
    w, V = np.linalg.eigh(h)
    for k, t in enumerate(ts):
        G = (V * np.exp(-1j * w * t)) @ V.T; P = np.abs(G) ** 2
        nu = P @ u0; nd = P @ d0
        for j, s in enumerate(sites): out[s][k] = eps[s] * (nu[j] - nd[j])
    return out


def nlce(Lx, Ly, amax, bmax, ts):
    """site-based linked-cluster sum over every rectangle up to amax x bmax of the target (independent of lc.expansion)"""
    up, dn, eps = init(Lx, Ly); N = Lx * Ly
    rects = [(x0, a, y0, b) for a in range(1, amax + 1) for b in range(1, bmax + 1) for x0 in range(Lx - a + 1) for y0 in range(Ly - b + 1)]
    m = {R: site_ms(Lx, Ly, R[0], R[2], R[1], R[3], up, dn, eps, Lx, ts) for R in rects}
    tot = np.zeros(len(ts))
    for R in rects:
        x0, a, y0, b = R
        for s in m[R]:
            sx, sy = s % Lx, s // Lx
            w = np.zeros(len(ts))
            for dxl, dxr, dyl, dyr in itertools.product((0, 1), repeat=4):   # Moebius: drop left / right column, bottom / top row
                xa, xb, ya, yb = x0 + dxl, x0 + a - dxr, y0 + dyl, y0 + b - dyr
                if not (xa <= sx < xb and ya <= sy < yb): continue
                R2 = (xa, xb - xa, ya, yb - ya)
                w += (-1) ** (dxl + dxr + dyl + dyr) * m[R2][s]
            tot += w
    return tot / N


def exact(Lx, Ly, ts, hole=None):
    """exact M_s(ts) of the whole target at U = 0"""
    up, dn, eps = init(Lx, Ly, hole); r = site_ms(Lx, Ly, 0, 0, Lx, Ly, up, dn, eps, Lx, ts)
    return sum(r.values()) / (Lx * Ly)


def window_u0(a, b, h, ts):
    """{t: m_R(t) per site} of an isolated a x b window run with local hole h (-1: none), local Neel x + y even -> up, at U = 0"""
    eps = np.array([(-1) ** (x + y) for y in range(b) for x in range(a)])
    up = np.array([1.0 if eps[i] > 0 and i != h else 0.0 for i in range(a * b)])
    dn = np.array([1.0 if eps[i] < 0 and i != h else 0.0 for i in range(a * b)])
    r = site_ms(a, b, 0, 0, a, b, up, dn, eps, a, ts)
    return dict(zip(ts, sum(r.values()) / (a * b)))
