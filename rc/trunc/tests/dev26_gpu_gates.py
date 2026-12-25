#!/usr/bin/env python3
"""GPU gate G10 of run_gates.sh on 18 qubits (c128, NP 2, sign seeds from 1000, circuits 0 and 1): the block commands of blocks_run.py end to
end (plan, run through wl21.py run, combine) against the dense CPU reference google_circ.c4_exact, an independent route (qubit space).
One line per check, parsed by waist/tests/check_gates.py: WL <name>: identical True|False, WL <name>: max |diff| <x> over <n> values.
GPU numbers from separate processes are compared to 1e-12, not bit for bit: the zexp sums use atomicAdd, so their last bits change
between runs (as in gates R1 and F9).
  G10a plan: the command's JSON = blocks_run.plan in process, for the residence sets W 8 (blocks of at most 5) and W 10 (at most 8 and 4)
  G10b W 8, M 5: two blocks joined by a cut edge. combine's F0, F_b and first order = the dense c4_exact of the rule-D modified circuits
       (Trunc with gate-indexed signs, seeds 1000 and 1001, the same Pauli pairs), which tests the base and block runs themselves; the
       one linked pair keeps every worldline, so the second-order value = F_bc = c4_exact of the original circuit; the first order is
       not exact (>= 1e-4 off on some circuit) and nothing fell back
  G10c W 10, M 8: one block holding all 8 dropped worldlines, whose run is the original circuit: first-order value = c4_exact
  G10d W 10, M 4: two blocks with no gate between them; the first order is not exact (>= 1e-4 on some circuit), because the blocks still
       couple through the kept worldlines (printed: the size of that error)
  G10e shared seeds: a run with SIGNS 3 and SIGNS_PAIR 2 records S 3 for base and blocks and S 2 for the pair; its first two samples of
       every config equal the SIGNS 2 run's to 1e-12; combine = blocks.value on the hand-built means (first order on 3 samples, pair
       factors on the first 2)
  G10f the driver strips what would change the rule: run with CCE=1, CCEJ, SEL=cut and GSIGN=0 in its environment gives records equal to
       the clean run's (rule D, gsign, S, seed0, NP, dt, kept set exact; c4 and samples to 1e-12), and its block-0 record equals a direct
       wl21.py run KEPT=K+block 0 (SIGNS 2, GSIGN 1)
  G10g reruns: run again skips every config and leaves the records unchanged; a rerun with other settings (SIGNS 3) into the same
       directory is refused and changes nothing; a config holding only some of the circuits stops the run with a nonzero exit before
       anything is computed, naming the file
usage: python dev26_gpu_gates.py PYG RC WORK      (PYG = python with cupy, RC = the rc directory, WORK = scratch directory, its
       subdirectory dev26_G10 is emptied first; env GZIP, GPU)"""
import sys, os, json, shutil, hashlib, subprocess, numpy as np
PYG, rc, work = sys.argv[1:4]; work = os.path.join(work, "dev26_G10"); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc")]
import blocks as bl, blocks_run as br
from google_circ import load, c4_exact
from trunc21 import pauli_pairs
from wl21 import Trunc
GPU = os.environ.get("GPU", "0"); n, ks, SEEDS, BR = 18, [0, 1], (1000, 1001), os.path.join(rc, "trunc", "blocks_run.py")
ENV = dict(os.environ, GPU=GPU, DT="c128", NP="2", SEED0="1000"); [ENV.pop(v, None) for v in ("CCE", "CCEJ", "SEL", "KEPT", "SIGNS_PAIR", "GSIGN")]
def ident(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape and a.size > 0
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)
def close(a, b, tol=1e-12): a, b = np.asarray(a, float), np.asarray(b, float); return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol))
def cmd(*a, **env):
    return subprocess.run([PYG, BR, *map(str, a)], env=dict(ENV, **{k: str(v) for k, v in env.items()}), capture_output=True, text=True)
def show(p, what):
    if p.returncode != 0: print(f"  {what} exit {p.returncode}:\n" + "\n".join("    " + x for x in (p.stdout + p.stderr).splitlines()[-12:]), flush=True)
def dense(k, K=None, seed=None):                                  # off-diagonal, NP 2, dense CPU: the original circuit, or rule D on K
    C = load(n, k); M = C if K is None else Trunc(C, len(K), seed, K=K, gsign=True).modified_circuit()
    return c4_exact(M) - np.mean([c4_exact(M, P1, P2) for P1, P2 in pauli_pairs(n, k, 2)])
def md5s(d): return {os.path.relpath(os.path.join(r, f), d): hashlib.md5(open(os.path.join(r, f), "rb").read()).hexdigest() for r, _, fs in os.walk(d) for f in fs if f == "vals.jsonl"}
rd = lambda d, lab: br.held(os.path.join(d, lab, "vals.jsonl"))
SAME = ("rule", "gsign", "S", "seed0", "NP", "dt", "kept_set")
def same_rec(a, b): return all(a[x] == b[x] for x in SAME) and close(a["off_per_sample"], b["off_per_sample"]) and close(a["c4"], b["c4"])

E = np.array([dense(k) for k in ks]); C0 = load(n, 0); P = {}
for W, M in ((8, 5), (10, 8), (10, 4)):
    K = Trunc(C0, W).K; p = cmd("plan", n, ",".join(map(str, K)), M); show(p, f"plan W {W} M {M}")
    P[(W, M)] = json.loads(p.stdout) if p.returncode == 0 else {}; json.dump(P[(W, M)], open(os.path.join(work, f"plan_w{W}_m{M}.json"), "w"))
    ident(f"G10a plan W {W} M {M}: the command = blocks_run.plan in process ({len(P[(W, M)].get('tiles', []))} blocks, linked pairs {P[(W, M)].get('linked_pairs')})",
          p.returncode == 0 and P[(W, M)] == br.plan(n, K, M))
def go(W, M, S, Sp=None, tag="", **env):
    f = os.path.join(work, f"plan_w{W}_m{M}.json"); o = os.path.join(work, f"w{W}_m{M}{tag}")
    p = cmd("run", f, o, ks[0], ks[-1] + 1, SIGNS=S, **({"SIGNS_PAIR": Sp} if Sp else {}), **env); show(p, f"run W {W} M {M} {tag}")
    q = cmd("combine", f, o); show(q, f"combine W {W} M {M} {tag}")
    return o, p.returncode == 0 and q.returncode == 0, (json.loads(q.stdout) if q.returncode == 0 else {})
o8, ok8, V8 = go(8, 5, 2); P8 = P[(8, 5)]
ident("G10b W 8 M 5: two blocks, one linked pair (0, 1) whose run keeps every worldline", ok8 and len(P8["tiles"]) == 2 and P8["linked_pairs"] == [[0, 1]] and P8["configs"][-1]["kept"] == list(range(n)))
if ok8:
    Dn = {c["label"]: np.array([np.mean([dense(k, c["kept"], s) for s in SEEDS]) for k in ks]) for c in P8["configs"][:3]}
    D1 = bl.value(Dn["base"], np.stack([Dn["b0"], Dn["b1"]], 1))["first"]
    diff("G10b W 8 M 5: combine's F0, F_b0, F_b1 and first order = dense c4_exact of the rule-D modified circuits (seeds 1000, 1001)",
         np.concatenate([V8["F0"], np.ravel(V8["Fb"]), V8["first"]]), np.concatenate([Dn["base"], np.stack([Dn["b0"], Dn["b1"]], 1).ravel(), D1]))
    diff("G10b W 8 M 5: second-order value = c4_exact off-diagonal of the original circuit", V8["value"], E)
    e1 = float(np.max(np.abs(np.array(V8["first"]) - E))); print(f"  first order off by up to {e1:.2e}", flush=True)
    ident("G10b W 8 M 5: the first order is not exact (>= 1e-4 on some circuit) and nothing fell back", e1 >= 1e-4 and V8["fallback_first"] == V8["fallback_second"] == 0)
o10, ok10, V10 = go(10, 8, 2)
ident("G10c W 10 M 8: one block holding all 8 dropped worldlines, no pairs", ok10 and len(P[(10, 8)]["tiles"]) == 1 and P[(10, 8)]["linked_pairs"] == [])
if ok10: diff("G10c W 10 M 8: first-order value = c4_exact off-diagonal of the original circuit", V10["value"], E)
_, ok4, V4 = go(10, 4, 2); e4 = float(np.max(np.abs(np.array(V4["value"]) - E))) if ok4 else 0.0
if ok4: print(f"  two unlinked blocks: first order off by up to {e4:.2e} (coupling through the kept worldlines)", flush=True)
ident("G10d W 10 M 4: two blocks with no gate between them, first order not exact (>= 1e-4)", ok4 and P[(10, 4)]["cut"] == 0 and len(P[(10, 4)]["tiles"]) == 2 and e4 >= 1e-4)
o3, ok3, V3 = go(8, 5, 3, 2, "_s3p2"); lab = [c["label"] for c in P8["configs"]]
if ok3 and ok8:
    S_ok = all(r["S"] == (2 if l[0] == "p" else 3) for l in lab for r in rd(o3, l).values())
    sh = all(close(rd(o3, l)[k]["off_per_sample"][:2], rd(o8, l)[k]["off_per_sample"]) for l in lab for k in ks)
    ident("G10e SIGNS 3, SIGNS_PAIR 2: S 3 for base and blocks, S 2 for the pair; the first two samples of every config = the SIGNS 2 run to 1e-12", S_ok and sh)
    m = lambda l, s: np.array([np.mean(rd(o3, l)[k]["off_per_sample"][:s]) for k in ks]); T = P8["tiles"]
    ref = bl.value(m("base", 3), np.stack([m(f"b{i}", 3) for i in range(len(T))], 1), [(0, 1)], m("p0_1", 2)[:, None], m("base", 2), np.stack([m(f"b{i}", 2) for i in range(len(T))], 1))
    diff("G10e combine (first order on 3 samples, pair factors on the first 2) = blocks.value on the hand-built means", V3["value"], ref["value"])
else: ident("G10e SIGNS 3, SIGNS_PAIR 2 runs and combines", False)
of, okf, _ = go(8, 5, 2, tag="_env", CCE=1, CCEJ=P8["tiles"][0][0], SEL="cut", GSIGN=0)
K0 = P8["configs"][1]["kept"]; d = os.path.join(work, "direct_b0"); os.makedirs(d)
q = subprocess.run([PYG, os.path.join(rc, "trunc", "wl21.py"), "run", str(n), str(len(K0)), "0", "2"], env=dict(ENV, SIGNS="2", GSIGN="1", KEPT=",".join(map(str, K0)), OUT=d), capture_output=True, text=True); show(q, "direct wl21 run")
ident("G10f run with CCE=1, CCEJ, SEL=cut, GSIGN=0 set: every record = the clean run's, and block 0 = a direct wl21.py run KEPT=K+block 0",
      okf and ok8 and q.returncode == 0 and all(same_rec(rd(of, l)[k], rd(o8, l)[k]) for l in lab for k in ks) and all(same_rec(br.held(os.path.join(d, "vals.jsonl"))[k], rd(o8, "b0")[k]) for k in ks))
pf = os.path.join(work, "plan_w8_m5.json"); h0 = md5s(o8); p = cmd("run", pf, o8, 0, 2, SIGNS=2); p3 = cmd("run", pf, o8, 0, 2, SIGNS=3)
ident("G10g a rerun skips every config and leaves the records unchanged; a rerun with SIGNS 3 into the same directory is refused and changes nothing",
      p.returncode == 0 and p.stdout.count("skip ") == len(P8["configs"]) and p3.returncode != 0 and "with other settings" in p3.stderr and md5s(o8) == h0)
o9 = os.path.join(work, "w8_m5_partial"); shutil.copytree(o8, o9); f = os.path.join(o9, "b0", "vals.jsonl"); L = open(f).readlines(); open(f, "w").write(L[0])
shutil.rmtree(os.path.join(o9, "b1")); shutil.rmtree(os.path.join(o9, "p0_1")); p = cmd("run", pf, o9, 0, 2, SIGNS=2)
ident("G10g a config holding circuit 0 only stops the run (nonzero exit, names the file) before block 1 or the pair is computed",
      p.returncode != 0 and "b0/vals.jsonl holds some of circuits" in p.stderr and not os.path.exists(os.path.join(o9, "b1")) and not os.path.exists(os.path.join(o9, "p0_1")))
print("@@GATE_DONE@@", flush=True)
