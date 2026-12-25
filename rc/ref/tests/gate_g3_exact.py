#!/usr/bin/env python3
"""G3 (code paths without truncation; reference = the dense evolution, whose gates G1 and G2 tie to Google). 18q circuit 0,
no insertion plus 2 samples. Every PathTube path run untruncated must reproduce the dense C4: computational-basis layer mode;
co-moving frame with and without realignment (frames, realignment rotations, frame-conjugated gates all exercised); the two-pass
rule through its record / backward / replay path, where also <v_t|chi_t> = C at every truncation point (adjoint identity) and
the replayed C equals pass 0. MPS at chi = 2^(n/2) (no bond truncation) on the unperturbed branch. The dense reference itself
against rc_circuits.c4_exact, a separately written echo (apply_moments / echo). Truncation points (m < N, trace): block fires
exactly after the last moment of each U (before X) and of each U^dag (before Z, and at the end), rmid the same with the U ends
random, layer after every moment; expected positions are derived here from the op list, not from run_pt's own test."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rc_circuits import load, c4_exact
from rc_methods import run_pt, run_pf, run_pf_b, run_mps, program
C = load(18, 0); N = 1 << C["n"]; rng = np.random.default_rng(4242)
S = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(2)]
ex = np.array(run_pt(C, S, N, "block")); res = {}
res["c4_exact_echo"] = max(abs(c4_exact(C, *(st if st is not None else (None, None))) - e) for st, e in zip(S, ex))
ops = program(C); U_end = [i for i in range(len(ops) - 1) if ops[i + 1][0] == "X"]
Ud_end = [i for i in range(len(ops)) if ops[i][0] == "m" and (i == len(ops) - 1 or ops[i + 1][0] == "Z")]
want = {"block": sorted(("amp", i) for i in U_end + Ud_end), "rmid": sorted([("rand", i) for i in U_end] + [("amp", i) for i in Ud_end]),
        "layer": [("amp", i) for i in range(len(ops)) if ops[i][0] == "m"]}
trace_ok = {}
for mode, w in want.items():
    tr = []; run_pt(C, S[:1], N // 2, mode, trace=tr); trace_ok[mode] = sorted(tr) == w
    print(f"NUM G3_trace_{mode}_count {len(tr)}")
res["pf"] = np.max(np.abs(np.array(run_pf(C, S, N, False, realign_always=True)) - ex))
res["pfno"] = np.max(np.abs(np.array(run_pf(C, S, N, True, realign_always=True)) - ex))
out, dadj, drep = run_pf_b(C, S, N, adjcheck=True); res["pfno_B"] = np.max(np.abs(np.array(out) - ex)); res["adjoint"] = dadj; res["replay"] = drep
res["mps"] = abs(run_mps(C, S[:1], 1 << (C["n"] // 2))[0] - ex[0])
for i, e in enumerate(ex): print(f"NUM G3_exact_C4_branch{i} {e:.17g}")
for k, v in res.items(): print(f"NUM G3_dev_{k} {v:.17g}")
tol = {"mps": 1e-8}; bad = [k for k, v in res.items() if not v < tol.get(k, 1e-10)] + [f"trace_{k}" for k, v in trace_ok.items() if not v]
print(f"GATE G3 {'PASS' if not bad else 'FAIL'}: untruncated paths vs dense, max " + ", ".join(f"{k} {v:.1e}" for k, v in res.items()) + f"; truncation points {trace_ok}" + (f"; failing {bad}" if bad else ""))
sys.exit(0 if not bad else 1)
