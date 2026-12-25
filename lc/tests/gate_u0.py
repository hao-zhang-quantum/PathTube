#!/usr/bin/env python3
"""PathTube-LC gates at U = 0, where every window and every target is solved exactly by the one-body propagator (lc/freefermion.py).
  G-LC1  telescoping: lc() over every rectangle of the target reproduces the exact target M_s (5x5, 6x6, the non-square 4x6, and
         4x6 and 3x5 with the hole off centre, which exercises run_key's hole argument and windows of other targets)
  G-LC2  lc() at the <= 4x4 order equals the site-based freefermion.nlce(L, L, 4, 4) (independent code: target sites, eps and
         occupations instead of run keys and classes) on 5x5 and 6x6; prints the U = 0 truncation errors of <= 4x4 and <= 4x5
  G-LC3  symmetry classes: every member of every class (windows up to 5x5 of the 5x5 and 6x6 targets) has the representative's
         M_R(t) = |R| m_R(t); class counts 96 runs -> 30 classes up to 4x4 and 16 windows -> 4 classes of 4x5 and 5x4
Tolerance 1e-12. Gate G-LCR compares the text of the G-LC1 (5x5) and G-LC2 lines, so keep it. Seconds on a laptop.
usage: python lc/tests/gate_u0.py   (exit 0 iff all pass)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lc import freefermion as ff
from lc.clusters import canon, classes, all_keys, rects, run_key
from lc.expansion import lc, ORDERS, TS

TOL = 1e-12
keys = all_keys(amax=5, bmax=5)                                     # every window of the 5x5 and 6x6 targets up to 5x5
W = {canon(k): ff.window_u0(*k, TS) for k in classes(keys)}
ok = True

ts, tot, fb = lc(W, 5, 5, lambda a, b: True, amax=5)
ex = ff.exact(5, 5, ts); d1 = np.max(np.abs(tot - ex)); ok &= d1 < TOL
print(f"G-LC1 5x5, all rectangles <= 5x5 vs exact 5x5: max |d| = {d1:.1e}  ({'pass' if d1 < TOL else 'FAIL'})")
W6 = {canon(k): ff.window_u0(*k, TS) for k in classes(all_keys(((6, 6), (4, 6)), amax=6, bmax=6))}
for Lx, Ly in ((6, 6), (4, 6)):
    ts, tot, fb = lc(W6, Lx, Ly, lambda a, b: True, amax=6)
    d = np.max(np.abs(tot - ff.exact(Lx, Ly, ts))); ok &= d < TOL and not fb
    print(f"G-LC1 {Lx}x{Ly}, all rectangles <= {Lx}x{Ly} vs exact {Lx}x{Ly}: max |d| = {d:.1e}  ({'pass' if d < TOL and not fb else 'FAIL'})")
for Lx, Ly, hole in ((4, 6, 1), (3, 5, 7)):
    kh = {run_key(Lx, Ly, R, hole) for R in rects(Lx, Ly, max(Lx, Ly), max(Lx, Ly))}
    Wh = {canon(k): ff.window_u0(*k, TS) for k in classes(kh)}
    ts, tot, fb = lc(Wh, Lx, Ly, lambda a, b: True, hole=hole)
    d = np.max(np.abs(tot - ff.exact(Lx, Ly, ts, hole))); ok &= d < TOL and not fb
    print(f"G-LC1 {Lx}x{Ly} hole at site {hole}, all rectangles vs exact: max |d| = {d:.1e}  ({'pass' if d < TOL and not fb else 'FAIL'})")

for L in (5, 6):
    ts, tot, fb = lc(W, L, L, ORDERS["<=4x4"])
    ref = ff.nlce(L, L, 4, 4, ts); d2 = np.max(np.abs(tot - ref)); ok &= d2 < TOL
    ts5, tot5, _ = lc(W, L, L, ORDERS["<=4x5"], amax=5)
    print(f"G-LC2 {L}x{L} <=4x4 window-based vs site-based nlce_u0: max |d| = {d2:.1e}  ({'pass' if d2 < TOL else 'FAIL'});"
          f"  U=0 orders at t=0.6/1.2: <=4x4 err {tot[30] - ff.exact(L, L, ts)[30]:+.4f}/{tot[60] - ff.exact(L, L, ts)[60]:+.4f},"
          f" <=4x5 err {tot5[30] - ff.exact(L, L, ts5)[30]:+.4f}/{tot5[60] - ff.exact(L, L, ts5)[60]:+.4f}")

cl = classes(keys); worst = 0.0
SR = lambda k: np.array([v for v in ff.window_u0(*k, TS).values()]) * k[0] * k[1]
for rep, mem in cl.items():
    v0 = SR(rep)
    for k in mem: worst = max(worst, float(np.abs(SR(k) - v0).max()))
n44 = classes(all_keys())
w45 = [R for L in (5, 6) for R in rects(L, L, 5, 5) if sorted((R[1], R[3])) == [4, 5]]
n45 = {canon(run_key(L, L, R)) for L in (5, 6) for R in rects(L, L, 5, 5) if sorted((R[1], R[3])) == [4, 5]}
counts = (len(all_keys()), len(n44), len(w45), len(n45))
c_ok = worst < TOL and counts == (96, 30, 16, 4); ok &= c_ok
print(f"G-LC3 classes at U = 0: {len(keys)} runs up to 5x5 in {len(cl)} classes, max |M_R - M_R(rep)| within classes = {worst:.1e};"
      f" up to 4x4 {counts[0]} runs -> {counts[1]} classes, 4x5/5x4 {counts[2]} windows -> {counts[3]} classes  ({'pass' if c_ok else 'FAIL'})")
print("ALL PASS" if ok else "GATE FAILED"); sys.exit(0 if ok else 1)
