#!/usr/bin/env python3
"""GPU gates F9 and B1 of run_gates.sh on 18 qubits (c128): the per-circuit selection, and the identity C4 = 1 without the butterfly.
One line per check, parsed by waist/tests/check_gates.py: WL <name>: identical True|False, WL <name>: max |diff| <x> over <n> values.
  F9  per-circuit selection (NP 2, screen seeds 1000-1003, circuits 0-3, from the W10 set in frontier_chain_18q.json):
      F9a  frontier.py select (the production command) gives the same final set, stop reason, screen count and toggle set as frontier.iterate
           in process. The toggles are compared as a set: production passes them as CCEJ, a set, and toggles at rounding level (rms ~1e-16)
           change order between GPU runs because the zexp sums use atomicAdd
      F9b  both equal the stored reference dev25_pc_18q.json, made on the same GPU screens by the loop of the production script (pc_a21.py,
           not in this package)
      F9c  the production route accepts a per-circuit set: wl21.py run CCE=1 KEPT=<circuit 0's final set> (SIGNS 4 from seed 1000) exits 0,
           records that set, and its rule-D samples equal the in-process screen of the same set to 1e-12
  B1  the no-butterfly identity, which every approximation of the echo must keep: without the butterfly X the two echoes are the
      identity, so C4 = <0|Z_m|0> = 1 in every branch. Recipe: remove the butterfly from the circuit (bf = []) and build the
      approximation from that circuit, with the kept set it has with the butterfly (an approximation whose ingredients depend on the
      butterfly, such as rule F's X flips, then sees no butterfly either)
      B1a  exact engine (GPUSim.c4, the circuit with bf = []), circuits 0 and 1, branch 0 and 2 Pauli pairs: |C4 - 1| <= 1e-12
      B1b  dense CPU reference (google_circ.c4_exact), circuit 0, branch 0 and 1 Pauli pair
      B1c  rule D (wl21 c4_wl) on the residence sets W 8, 12, 14, gate-indexed seeds 1000, 1001, circuits 0 and 1, 3 branches; and rule F
           (flip21 c4_flip, FLIP mf, LAM 1) on W 8, 12. Both hold by construction (rule D runs one U_hi table both ways; rule F without
           the butterfly has pX = 0, so each echo's two copies are equal and only Z flips between the echoes remain): the rule-F case checks
           that c4_flip pairs each echo's two copies (Z flips drawn, nz > 0, gated) and that pX vanishes without the butterfly
      B1d  detection power: the gate's own echo with U_hi^dag taken from another sign draw (seed + 1) moves C4 away from 1 by >= 1e-3 in every
           case; the same echo with U_hi^dag from the same draw equals c4_wl to 1e-12; with the butterfly C4 is not 1 (>= 1e-3); and the
           wrong recipe (rule F built with the butterfly, then the X removed) breaks the identity in some case (>= 1e-3)
usage: python dev25_gpu_gates.py F9|B1 PYG RC WORK      (PYG = python with cupy, RC = the rc directory, WORK = scratch directory, its
       subdirectory dev25_F9 or dev25_B1 is emptied first; env GZIP, GPU)"""
import sys, os, json, shutil, subprocess, numpy as np
sec, PYG, rc, work = sys.argv[1:5]; work = os.path.join(work, "dev25_" + sec); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc"), os.path.join(rc, "trunc", "tests")]
import frontier as fr
from google_circ import load, c4_exact, PX, PZ
from trunc21 import GPUSim, pauli_pairs
from wl21 import Trunc, c4_wl
from flip21 import flip_probs, sign_sets, with_signs, c4_flip
GPU = os.environ.get("GPU", "0"); n = 18
def ident(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape and a.size > 0
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)

if sec == "F9":
    K0 = [K for W, K, _ in json.load(open(os.path.join(rc, "trunc", "tests", "frontier_chain_18q.json"))) if W == 10][0]; got = {}
    for k in range(4):
        o = os.path.join(work, f"k{k}"); e = dict(os.environ, NP="2", DT="c128", GPU=GPU)
        p = subprocess.run([PYG, os.path.join(rc, "trunc", "frontier.py"), "select", str(n), str(k), ",".join(map(str, K0)), "4", o], env=e, capture_output=True, text=True)
        if p.returncode != 0: print("  select failed:\n" + "\n".join("    " + x for x in (p.stdout + p.stderr).splitlines()[-15:]), flush=True)
        P = json.load(open(os.path.join(o, "pc.json"))) if p.returncode == 0 else {}
        scr = fr.Screener(n, [k], range(1000, 1004), 2, GPU, "c128"); K, why, r, fw, _, rec = fr.iterate(scr, K0, fr.must_of(load(n, k)), n)
        got[k] = dict(final=K, why=why, screens=r, rounds=[dict(set=x["set"], added=x["added"], removed=x["removed"], why=x["why"]) for x in rec])
        print(f"  k{k}: {why} after {r} screens; in {sorted(set(K) - set(K0))} out {sorted(set(K0) - set(K))}", flush=True)
        ident(f"F9a k{k} frontier.py select exit 0 = in-process iterate (final set, stop reason, screens, toggle set)",
              p.returncode == 0 and P.get("final_set") == K and P.get("why") == why and P.get("screens") == r and P.get("start_set") == K0 and sorted(P.get("toggles", [])) == sorted(fr.top_toggles(fw, 16)))
    json.dump(got, open(os.path.join(work, "pc_18q.json"), "w")); ref_p = os.path.join(rc, "trunc", "tests", "dev25_pc_18q.json")
    if os.path.exists(ref_p):
        R = json.load(open(ref_p)); ident("F9b per-circuit selection on circuits 0-3 = pc_a21 select_one round by round (stored reference)",
                                          R["pc_a21_md5"].startswith("16ee7884") and all(R["cases"][str(k)] == got[k] for k in range(4)))
    else: print(f"SKIP F9 reference (no {os.path.basename(ref_p)}; this run's selections are in {work}/pc_18q.json)", flush=True)
    K = got[0]["final"]; o = os.path.join(work, "cce_k0"); os.makedirs(o)
    e = dict(os.environ, DT="c128", NP="2", SIGNS="4", SEED0="1000", GSIGN="1", CCE="1", KEPT=",".join(map(str, K)), OUT=o)
    code = subprocess.run([PYG, os.path.join(rc, "trunc", "wl21.py"), "run", str(n), str(len(K)), "0", "1"], env=e, stdout=open(os.path.join(o, "log"), "w"), stderr=subprocess.STDOUT).returncode
    R = [json.loads(l) for l in open(os.path.join(o, "vals.jsonl"))] if code == 0 else [{}]
    ident("F9c wl21 run CCE=1 on circuit 0's per-circuit set: exit 0, one record, the set recorded", code == 0 and len(R) == 1 and R[0].get("kept_set") == K and R[0].get("rule") == "D-CCE1")
    diff("F9c its rule-D samples vs the in-process screen of the same set", R[0].get("off0_per_sample", [np.nan] * 4), fr.Screener(n, [0], range(1000, 1004), 2, GPU, "c128").off(K))

elif sec == "B1":
    sim = GPUSim(GPU, "c128"); C = {k: load(n, k) for k in (0, 1)}; Cn = {k: dict(C[k], bf=[]) for k in C}; pp = {k: pauli_pairs(n, k, 2) for k in C}
    v = [sim.c4(Cn[k], *P) for k in C for P in [(None, None)] + list(pp[k])]; diff("B1a exact engine without the butterfly: |C4 - 1|, circuits 0-1, 3 branches", v, np.ones(len(v)))
    v = [c4_exact(Cn[0])] + [c4_exact(Cn[0], *pp[0][0])]; diff("B1b dense CPU reference without the butterfly: |C4 - 1|, circuit 0, 2 branches", v, np.ones(2))
    v, vf, nz = [], [], 0
    for k in C:
        for W in (8, 12, 14):
            K = sorted(Trunc(C[k], W, 0).K)
            for s in (1000, 1001):
                T = Trunc(Cn[k], W, s, K=K, gsign=True); assert T.cut > 0 and T.xbits == []; sim.cache.clear(); v += [c4_wl(sim, T)] + [c4_wl(sim, T, *P) for P in pp[k]]
                if W == 14: continue
                sets, nf = sign_sets(Cn[k], flip_probs(Cn[k], T, "mf"), s, 1.0, "xz"); TT = [with_signs(T, g) for g in sets]; nz += nf; sim.cache.clear()
                vf += [c4_flip(sim, TT)] + [c4_flip(sim, TT, *P) for P in pp[k]]
    diff("B1c rule D without the butterfly: |C4 - 1|, circuits 0-1, W 8 12 14, seeds 1000-1001, 3 branches", v, np.ones(len(v)))
    diff(f"B1c rule F (mf, LAM 1) without the butterfly: |C4 - 1|, circuits 0-1, W 8 12, seeds 1000-1001, 3 branches ({nz} flips drawn)", vf, np.ones(len(vf)))
    ident(f"B1c rule F drew Z flips between the echoes ({nz} > 0), so its two echoes used different sign tables", nz > 0)
    def c4_mut(T, Hd, xbits):
        """c4_wl's branch 0 with U_hi^dag taken from Hd (detection power of B1)"""
        cp = sim.cp; W = T.W; x = cp.zeros(1 << W, sim.dt); x[0] = 1
        for half in (0, 1):
            if half: sim.ap(x, W, ("1q", PZ, T.zbit))
            sim.run_ops(x, W, T.lo, False); sim.run_ops(x, W, T.hi, False)
            for i in xbits: sim.ap(x, W, ("1q", PX, i))
            sim.run_ops(x, W, Hd.hi, True); sim.run_ops(x, W, T.lo, True)
        out = cp.zeros(1, np.float64); sim.kz((1024,), (256,), (x, np.int64(1 << W), np.int32(T.zbit), out)); return float(out.get()[0])
    same, mut, bfly, wrong, nx = [], [], [], [], 0
    for k in C:
        for W in (8, 12):
            T = Trunc(C[k], W, 1000, gsign=True); T2 = Trunc(Cn[k], W, 1001, K=T.K, gsign=True); Tn = Trunc(Cn[k], W, 1000, K=T.K, gsign=True); sim.cache.clear()
            same.append((c4_mut(T, T, T.xbits), c4_wl(sim, T))); bfly.append(abs(c4_wl(sim, T) - 1)); mut.append(abs(c4_mut(Tn, T2, []) - 1))
            sets, nf = sign_sets(C[k], flip_probs(C[k], T, "mf"), 1000, 1.0, "xz"); TT = [with_signs(T, g) for g in sets]; nx += nf
            for t in TT: t.xbits = []
            sim.cache.clear(); wrong.append(abs(c4_flip(sim, TT) - 1))
    diff("B1d the gate's echo with U_hi^dag from the same draw = c4_wl (butterfly on)", [a for a, _ in same], [b for _, b in same])
    ident(f"B1d U_hi^dag from another sign draw breaks the identity in every case: smallest |C4 - 1| {min(mut):.3e} >= 1e-3", min(mut) >= 1e-3)
    ident(f"B1d with the butterfly C4 is not 1: smallest |C4 - 1| {min(bfly):.3e} >= 1e-3", min(bfly) >= 1e-3)
    ident(f"B1d the wrong recipe (rule F built with the butterfly, X removed after) breaks it: largest |C4 - 1| {max(wrong):.3e} >= 1e-3 ({nx} flips drawn)", max(wrong) >= 1e-3)
print("@@GATE_DONE@@", flush=True)
