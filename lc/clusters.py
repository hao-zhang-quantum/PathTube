#!/usr/bin/env python3
"""Rectangular windows of a target lattice, their run keys and their symmetry classes (PathTube-LC).

Target: an Lx x Ly open lattice, site index y * Lx + x, initial state Neel (x + y even -> up) with one hole at hole_of(Lx, Ly) =
(Lx // 2, Ly // 2), the convention of the orbital engine (HOLES=center) and of the exact sector solver.
Window R = (x0, a, y0, b): the rectangle [x0, x0 + a) x [y0, y0 + b) of the target. Evolved alone with open edges from the target's
initial state restricted to it, it is fully described by its run key (a, b, h): width, height and the hole's index y * a + x in the
window's own site order, or -1 when the hole lies outside. Since x0 + y0 shifts the Neel pattern of the target by a global spin flip at
most, every window run uses the local Neel convention (x + y even -> up in window coordinates) and M_R (local eps) is unchanged.
Classes: the reflections x -> a-1-x, y -> b-1-y and the transpose map a run onto another run with the same M_R(t) (each image is the
original up to a global spin flip); canon() is the smallest image, the class key. Gate G-LC3 checks the classes at U = 0, G-LCR at
U = 4, 8 on exact windows. Usage: python lc/clusters.py [Lx Ly ...] lists the run classes of the targets (default 5 5 6 6)."""
import itertools
from math import comb


def hole_of(Lx, Ly):
    """site index of the target's hole: (Lx // 2, Ly // 2), as HOLES=center of the engines"""
    return (Ly // 2) * Lx + Lx // 2


def rects(Lx, Ly, amax=4, bmax=4):
    """every rectangle (x0, a, y0, b) of the target with 1 <= a <= amax, 1 <= b <= bmax (this order is the order of the sum in lc())"""
    return [(x0, a, y0, b) for a in range(1, min(amax, Lx) + 1) for b in range(1, min(bmax, Ly) + 1)
            for x0 in range(Lx - a + 1) for y0 in range(Ly - b + 1)]


def run_key(Lx, Ly, R, hole=None):
    """run key (a, b, h) of window R of the Lx x Ly target; h = local index of the hole, -1 if outside (hole: default hole_of)"""
    x0, a, y0, b = R
    h = hole_of(Lx, Ly) if hole is None else hole
    hx, hy = h % Lx, h // Lx
    return (a, b, (hy - y0) * a + (hx - x0) if x0 <= hx < x0 + a and y0 <= hy < y0 + b else -1)


def images(a, b, h):
    """the eight images of run (a, b, h) under x, y reflection and transpose (with repeats)"""
    pts = [(h % a, h // a)] if h >= 0 else []
    out = []
    for tr in (False, True):
        A, B = (b, a) if tr else (a, b)
        for fx, fy in itertools.product((0, 1), (0, 1)):
            if h < 0:
                out.append((A, B, -1)); continue
            x, y = pts[0]
            if tr: x, y = y, x
            if fx: x = A - 1 - x
            if fy: y = B - 1 - y
            out.append((A, B, y * A + x))
    return out


def canon(k):
    """class key of run k: its smallest image"""
    return min(images(*k))


def all_keys(targets=((5, 5), (6, 6)), amax=4, bmax=4):
    """sorted distinct run keys of every window up to amax x bmax of the targets"""
    return sorted({run_key(L, M, R) for L, M in targets for R in rects(L, M, amax, bmax)})


def classes(keys):
    """{representative: sorted members}; the representative is the smallest member (the run that is computed)"""
    cl = {}
    for k in keys: cl.setdefault(canon(k), []).append(k)
    return {min(m): sorted(m) for m in cl.values()}


def representatives(keys):
    """{class key: representative run} over the given run keys (the run whose exact window stands for the class)"""
    return {canon(r): r for r in classes(keys)}


def occupation(a, b, h):
    """local Neel lists (x + y even -> up) with the hole's electron removed: (up sites, down sites), the VBS_UP / VBS_DN of mpgpu"""
    up = [s for s in range(a * b) if ((s % a) + (s // a)) % 2 == 0 and s != h]
    dn = [s for s in range(a * b) if ((s % a) + (s // a)) % 2 == 1 and s != h]
    return up, dn


def dim(a, b, h):
    """dimension of the window's (N_up, N_dn) sector; a complete list holds that many determinants"""
    up, dn = occupation(a, b, h)
    n = a * b
    return comb(n, len(up)) * comb(n, len(dn))


def plaq_part(a, b):
    """PART of mpgpu: the 2x2 plaquettes covering an even a x b window, sites y * a + x"""
    assert a % 2 == 0 and b % 2 == 0
    return ";".join(",".join(str((y0 + dy) * a + x0 + dx) for dy in (0, 1) for dx in (0, 1))
                    for y0 in range(0, b, 2) for x0 in range(0, a, 2))


if __name__ == "__main__":
    import sys
    v = [int(x) for x in sys.argv[1:]] or [5, 5, 6, 6]
    tg = tuple(zip(v[::2], v[1::2]))
    for amax, bmax in ((4, 4), (5, 5)):
        keys = all_keys(tg, amax, bmax)
        cl = classes(keys)
        print(f"targets {tg}, windows up to {amax}x{bmax}: {len(keys)} runs -> {len(cl)} classes (a b h members dim)")
        for rep in sorted(cl, key=lambda k: (k[0] * k[1], k)):
            print(" ", *rep, len(cl[rep]), dim(*rep))
