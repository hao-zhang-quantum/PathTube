#!/usr/bin/env python3
"""PathTube-LC gate G-LC4: the readers and the assembly's refusals on small hand-written files (independent of any stored data).
  a  orbital results file: rows 'step' with t, ms, msN, Z2 -> (ms, msN, 1 - Z2); of two runs with one label the longer one is kept
  b  plaquette run: raw = Z2 x normalized exactly, Z2 from the engine log or from a 't 1-Z2' table (same values), Z2(0) = 1;
     a dump time without a Z2 line is refused
  c  fine(): a 0.04-grid series is splined onto 0.02 (the 0.04 points kept to 1e-14, a smooth function to 1e-6), a gap is refused, a 0.1 grid
     is returned as it is
  d  extrap_w(): exact on a series linear in the discarded weight; equal weights give the second run
  e  exact windows: a table entry takes precedence over a log, per-site value = M_R / |R|, an incomplete log is left out
  f  lc() without a fallback refuses a missing class; a fallback is counted once per class
usage: python lc/tests/gate_readers.py   (exit 0 iff all pass)"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lc import readers as rd
from lc.expansion import lc, ORDERS, TS
from lc.clusters import canon

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"G-LC4{name} {detail}  ({'pass' if cond else 'FAIL'})")


with tempfile.TemporaryDirectory() as D:
    P = lambda n: os.path.join(D, n)
    # a: orbital results files (two windows of one label; the second reaches further)
    rows = lambda ts: "".join(f"step\tstep={i}\tt={t!r}\tms={0.9 - 0.1 * t!r}\tmsN={0.91 - 0.1 * t!r}\tZ2={1 - 0.01 * t!r}\n" for i, t in enumerate(ts))
    open(P("orb_U8_c_m1e6.res"), "w").write("# header\n" + rows([0.01, 0.02]))
    os.makedirs(P("second")); open(P("second/orb_U8_c_m1e6.res"), "w").write(rows([0.01, 0.02, 0.03]))
    r = rd.read_orbital_res(P("orb_U8_c_m1e6.res"))
    check("a", r[0.02] == (0.9 - 0.1 * 0.02, 0.91 - 0.1 * 0.02, 1.0 - (1 - 0.01 * 0.02)) and sorted(r) == [0.01, 0.02]
          and max(rd.runs_44(8, "c", [D, P("second")])["orb:1e6"]) == 0.03, "res rows read; longer run kept")
    # b: plaquette run, Z2 from the engine log and from a table
    open(P("plq_U8_c_k1e6.out"), "w").write("".join(f"step {k} t {0.02 * k:.4f} kept 10 lost 0 1-Z2 {1e-3 * k:.6e} wall 1\n" for k in range(1, 5)))
    open(P("z2.txt"), "w").write("# t 1-Z2\n" + "".join(f"{0.02 * k:.4f} {1e-3 * k:.6e}\n" for k in range(1, 5)))
    open(P("plq_U8_c_k1e6_ms.tsv"), "w").write("# t kept M_s n_d tr\n" + "".join(f"{0.04 * k:.4f} 10 {0.9 - 0.05 * k:.10f} 0 0\n" for k in range(3)))
    p1 = rd.read_plaquette(P("plq_U8_c_k1e6_ms.tsv"), P("plq_U8_c_k1e6.out")); p2 = rd.read_plaquette(P("plq_U8_c_k1e6_ms.tsv"), P("z2.txt"))
    raw_ok = all(v[0] == (1.0 - 1e-3 * round(t / 0.02)) * v[1] for t, v in p1.items() if t > 0) and p1[0.0] == (0.9, 0.9)
    check("b", raw_ok and p1 == p2, f"raw = Z2 x normalized at {len(p1)} times; log and table agree")
    open(P("short.out"), "w").write("step 1 t 0.0200 kept 10 lost 0 1-Z2 1e-3\n")
    try: rd.read_plaquette(P("plq_U8_c_k1e6_ms.tsv"), P("short.out")); refused = False
    except ValueError: refused = True
    check("b2", refused, "dump time without Z2 refused")
# c: fine()
t4 = np.round(0.04 * np.arange(31), 4); f = lambda t: np.cos(1.3 * t) * np.exp(-0.4 * t)
d4 = {t: f(t) for t in t4}; df = rd.fine(d4); tf = np.array(sorted(df))
knot = max(abs(df[t] - d4[t]) for t in t4)
err = max(abs(df[t] - f(t)) for t in tf)
d10 = {t: f(t) for t in np.round(0.1 * np.arange(13), 4)}
try: rd.fine({t: v for t, v in d4.items() if abs(t - 0.4) > 1e-9}); gap = False
except ValueError: gap = True
check("c", knot < 1e-14 and err < 1e-6 and len(tf) == 61 and rd.fine(d10) is d10 and gap,
      f"0.04 points kept to {knot:.0e}, spline error {err:.1e} on {len(tf)} points, 0.1 grid untouched, gap refused {gap}")
# d: extrap_w()
r1 = {t: (0.5 + 0.3 * w, 0.0, w) for t, w in ((0.1, 0.02), (0.2, 0.05))}; r2 = {t: (0.5 + 0.3 * w, 0.0, w) for t, w in ((0.1, 0.01), (0.2, 0.05))}
x = rd.extrap_w(r1, r2)
check("d", abs(x[0.1] - 0.5) < 1e-12 and x[0.2] == r2[0.2][0], f"extrapolated {x[0.1]:.15f} (exact 0.5); equal weights give the second run")
# e: exact windows
with tempfile.TemporaryDirectory() as D:
    P = lambda n: os.path.join(D, n)
    open(P("tab_U8.tsv"), "w").write("# a b h M_R\n2 2 0 " + " ".join(f"{3 - 0.01 * k:.12f}" for k in range(61)) + "\n")
    os.makedirs(P("logs"))
    log = lambda v: "SectorED header\n" + "".join(f"  step {k:2d} ms={v:.6f} nd=0 |1-norm|=0\n" for k in range(60))
    open(P("logs/U8_2x2_h0.log"), "w").write(log(0.5)); open(P("logs/U8_2x3_h-1.log"), "w").write(log(0.25))
    open(P("logs/U8_3x3_h4.log"), "w").write(log(0.25)[:200])
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): ex = rd.ExactWindows(8, [P("tab_U{U}.tsv")], [P("logs")])
    s = ex.per_site((2, 3, -1), 2, 3)
    e_ok = (ex.M(2, 2, 0)[1] == float(f"{3 - 0.01:.12f}") and s[TS[0]] == 1.0 and s[TS[5]] == 6 * 0.25 / 6 and (3, 3, 4) not in ex.runs()
            and buf.getvalue().startswith("incomplete"))
    check("e", e_ok, "table before log, per-site value, incomplete log left out")
# f: lc() refusals and fallback count
W = {canon((1, 1, -1)): {t: 1.0 for t in TS}}
try: lc(W, 2, 2, ORDERS["<=2x2"]); refused = False
except KeyError: refused = True
calls = []
ts, tot, fb = lc(W, 2, 2, ORDERS["<=2x2"], fallback=lambda k: calls.append(k) or {t: 0.5 for t in TS})
check("f", refused and fb == {canon((1, 1, 0)), canon((1, 2, -1)), canon((1, 2, 0)), canon((2, 2, 3))} and len(ts) == 61,
      f"missing class refused; {len(fb)} fallback classes counted ({len(calls)} calls)")
print("ALL PASS" if ok else "GATE FAILED"); sys.exit(0 if ok else 1)
