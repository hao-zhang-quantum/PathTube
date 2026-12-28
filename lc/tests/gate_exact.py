#!/usr/bin/env python3
"""PathTube-LC gates on the exact windows and on the curves of the paper.
  G-LC5  lc/exact/exact_window.cpp, compiled here in double and single precision, against
         a  the one-body propagator (lc/freefermion.py) at U = 0, windows 3x3, 2x4 and 3x4
         b  the stored windows (repro/72q_magnetization/reference) at U = 4 and 8, all classes of up to 9 sites and one of 3x4. These come
            from other programs: the GPU solver (core/cpp/gpu/exact_sector.cu), a sparse-matrix evolution, and dense matrices for 1x5
         Double precision: 1e-8 for the sum over the window. Single precision: 2e-6 per site, the rounding of about 700 applications of H
         c  arguments out of range are refused
  G-LC6  repro/72q_magnetization/curves.py: the distances stated in the paper hold on the stored windows
CXX: the C++ compiler with OpenMP (default g++). usage: python lc/tests/gate_exact.py   (exit 0 iff all pass)"""
import os, re, sys, subprocess, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
from lc import freefermion as ff
from lc.expansion import TS
from lc.readers import ExactWindows, read_sectored_log

REF = os.path.join(ROOT, "repro", "72q_magnetization"); ok = True


def check(name, cond, detail="", value=None):
    global ok
    ok &= bool(cond)
    print(f"{name} {detail}  ({'pass' if cond else 'FAIL' + ('' if value is None else f': {value:.1e}')})")


with tempfile.TemporaryDirectory() as D:
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("GATE_THREADS", "4")}

    def run(prog, a, b, U, h):
        """M(t_k) of one window from the program, read by the reader that the assembly uses"""
        log = os.path.join(D, "w.log")
        with open(log, "w") as f: subprocess.run([prog, str(a), str(b), str(U), "1.2", "60"], env={**env, "HOLE": str(h)}, stdout=f, check=True)
        return read_sectored_log(log, a, b, h)
    for label, flags, tol, per_site in (("double", [], 1e-8, False), ("single", ["-DSINGLE"], 2e-6, True)):
        prog = os.path.join(D, label)
        subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-march=native", "-ffast-math", "-fopenmp", "-std=c++17", *flags, "-o", prog,
                        os.path.join(ROOT, "lc", "exact", "exact_window.cpp")], check=True)

        def difference(U, windows):
            """the largest difference between the program and the exact M(t_k); windows: {(a, b, h): M}"""
            return max(np.max(np.abs(run(prog, *k[:2], U, k[2]) - M)) / (k[0] * k[1] if per_site else 1) for k, M in windows.items())
        what = f"max |{'dm' if per_site else 'dM'}| < {tol:g}"
        free = {k: k[0] * k[1] * np.array([ff.window_u0(*k, TS)[t] for t in TS]) for k in ((3, 3, 4), (2, 4, -1), (3, 4, 4))}
        d = difference(0, free); check(f"G-LC5a {label}, U = 0:", d < tol, what, d)
        for U in (4, 8):
            ex = ExactWindows(U, [os.path.join(REF, "reference", "exact_windows_U{U}.tsv")])
            keys = [k for k in ex.runs() if k[0] * k[1] <= 9 and k[0] * k[1] > (k[2] >= 0)] + [(3, 4, 4)]
            d = difference(U, {k: ex.M(*k) for k in keys}); check(f"G-LC5b {label}, U = {U}, {len(keys)} windows:", d < tol, what, d)
    bad = [(["3", "3", "8", "1.2", "60"], "9"), (["3", "3", "8", "1.2"], "4"), (["3", "3", "8", "100", "1"], "4")]
    codes = [subprocess.run([prog, *a], env={**env, "HOLE": h}, capture_output=True).returncode for a, h in bad]
    check("G-LC5c", all(c == 2 for c in codes), "bad arguments refused")
r = subprocess.run([sys.executable, os.path.join(REF, "curves.py")], capture_output=True, text=True)
print(r.stdout + r.stderr, end=""); check("G-LC6", r.returncode == 0, "curves of the paper")
sys.exit(0 if ok else 1)
