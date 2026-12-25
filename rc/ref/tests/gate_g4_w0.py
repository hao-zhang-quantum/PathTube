#!/usr/bin/env python3
"""G4 (the two-pass rule reduces to the one-pass rule): with W = 0 the score is |v|^2/sum, so pt_pfno_B must select exactly what
pt_layer_pfno selects and return bit-identical values (truncated, m = 10000 of 2^18; circuits 0 and 1; no insertion + 2 samples).
With W = 3 the values must differ, which shows that the observable term acts. Bit identity needs the record of pass 0 to store the
realignment W itself."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rc_circuits import load
from rc_methods import run_pf, run_pf_b
same = True; diff3 = 0.0
for k in (0, 1):
    C = load(18, k); rng = np.random.default_rng(4242 + k); S = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(2)]
    a = run_pf(C, S, 10000, True); b0 = run_pf_b(C, S, 10000, w=0.0); b3 = run_pf_b(C, S, 10000, w=3.0)
    same &= a == b0; diff3 = max(diff3, float(np.max(np.abs(np.array(b3) - np.array(a)))))
    for i, (x, y) in enumerate(zip(a, b3)): print(f"NUM G4_c{k}_b{i}_pfno {x:.17g}"); print(f"NUM G4_c{k}_b{i}_pfnoB_W3 {y:.17g}")
ok = same and diff3 > 1e-8
print(f"GATE G4 {'PASS' if ok else 'FAIL'}: W=0 two-pass == one-pass bit for bit: {same}; W=3 differs by up to {diff3:.1e}")
sys.exit(0 if ok else 1)
