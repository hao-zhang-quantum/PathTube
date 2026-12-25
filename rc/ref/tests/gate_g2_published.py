#!/usr/bin/env python3
"""G2 (independent axis: Google's own simulation). Our exact off-diagonal values (dense, our Pauli samples, seeds as in rc_compare) on the 50
18-qubit circuits of fig4c against the values Google published (their simulator, their 20 samples, so agreement is up to sampling
noise). Pass: Pearson >= 0.99 and |mean difference| < 0.003. Negative control: with the insertion moment of the formula in the archive's
run.py (depth//2 + shift, which counts cycles as moments) the correlation must fall below 0.99.
usage: gate_g2_published.py [nproc]"""
import sys, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rc_circuits import load, published_offdiag, DSHIFT
from rc_methods import run_pt
from rc_linalg import pear
def off(a):
    k, wrong = a; C = load(18, k)
    if wrong: C["d"] = C["depth"] // 2 + DSHIFT[18]
    rng = np.random.default_rng(4242 + k); strings = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(20)]
    v = run_pt(C, strings, 1 << C["n"], "block"); return v[0] - float(np.mean(v[1:]))
if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        ours = np.array(p.map(off, [(k, False) for k in range(50)])); neg = np.array(p.map(off, [(k, True) for k in range(50)]))
    pub = published_offdiag(18)[:50]; r, rn, dm = pear(ours, pub), pear(neg, pub), float(np.mean(ours - pub))
    print(f"NUM G2_corr {r:.17g}"); print(f"NUM G2_mean_diff {dm:.17g}"); print(f"NUM G2_negative_corr {rn:.17g}")
    print(f"NUM G2_off_circuit0 {ours[0]:.17g}")
    ok = r >= 0.99 and abs(dm) < 0.003 and rn < 0.99
    print(f"GATE G2 {'PASS' if ok else 'FAIL'}: corr(ours, published) {r:.4f}, mean diff {dm:+.4f}; run.py insertion moment gives {rn:.4f}")
    sys.exit(0 if ok else 1)
