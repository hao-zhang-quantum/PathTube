#!/usr/bin/env python3
"""GPU gate F4 of run_gates.sh: the frontier rule (rc/trunc/frontier.py) on 18 qubits (c128, NP 2, circuits 0-7, gate-indexed seeds
1000-1001). One line per check, parsed by waist/tests/check_gates.py:
  WL <name>: identical True|False          WL <name>: max |diff| <x> over <n> values
  F4  the in-process screen (frontier.Screener) gives the same off per (circuit, seed) as the production route (wl21.py run, rule D,
      KEPT, SIGNS 2) for the residence set W12 and for one toggled set
  F5  connectivity: the disconnected residence set W6 gives |off| <= 1e-12 on every (circuit, seed); the connected W8 gives some |off| >= 1e-6
  F6  the in-process chain from the residence set W14 down to W8 (drop 2, iterate, cycle stop): it visits W14, 12, 10, 8, every step
      ends converged, cycle or maxr after 1 to MAXR screens, every set has W worldlines and holds the measurement and butterfly worldlines,
      and the trajectory (final set and how each step ended) equals the stored reference frontier_chain_18q.json
usage: python frontier_gpu_gates.py PYG RC WORK      (PYG = python with cupy, RC = the rc directory, WORK = scratch directory, its
       subdirectory frontier is emptied first; env GZIP, GPU)"""
import sys, os, json, shutil, subprocess, numpy as np
PYG, rc, work = sys.argv[1:4]; work = os.path.join(work, "frontier"); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc")]
import frontier as fr
from google_circ import load
from wl21 import Trunc
def ident(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)
n = 18; C0 = load(n, 0); must = fr.must_of(C0); scr = fr.Screener(n, range(8), (1000, 1001), 2, os.environ.get("GPU", "0"), "c128")
K12 = sorted(Trunc(C0, 12, 0).K); j = min(set(range(n)) - set(K12))
for lab, K in (("residence W12", K12), (f"W12 + {j}", sorted(K12 + [j]))):
    o = os.path.join(work, lab.replace(" ", "_").replace("+", "p")); os.makedirs(o)
    e = dict(os.environ, DT="c128", NP="2", SIGNS="2", SEED0="1000", GSIGN="1", KEPT=",".join(map(str, K)), OUT=o)
    code = subprocess.run([PYG, os.path.join(rc, "trunc", "wl21.py"), "run", str(n), str(len(K)), "0", "8"], env=e, stdout=open(os.path.join(o, "log"), "w"), stderr=subprocess.STDOUT).returncode
    R = {json.loads(l)["k"]: json.loads(l) for l in open(os.path.join(o, "vals.jsonl"))}
    ident(f"F4 wl21 run for {lab} exit 0, 8 circuits, kept_set recorded", code == 0 and sorted(R) == list(range(8)) and all(R[k]["kept_set"] == K for k in R))
    diff(f"F4 in-process screen vs wl21 run, {lab}", scr.off(K), [R[k]["off_per_sample"][s] for k in range(8) for s in (0, 1)])
K6, K8 = sorted(Trunc(C0, 6, 0).K), sorted(Trunc(C0, 8, 0).K)
o6, o8 = np.abs(scr.off(K6)), np.abs(scr.off(K8))
print(f"WL F5 disconnected residence W6, largest |off|: max |diff| {o6.max():.3e} over {o6.size} values", flush=True)
ident("F5 connected residence W8 has some |off| >= 1e-6", o8.max() >= 1e-6)
ident("F5 the static check agrees (W6 disconnected, W8 connected on circuit 0)", not fr.connected(C0, K6) and fr.connected(C0, K8))
traj = fr.chain(scr, sorted(Trunc(C0, 14, 0).K), 8, must, log=lambda s: print("  " + s, flush=True))
ident("F6 the chain visits W14, 12, 10, 8; each step ends converged, cycle or maxr after 1 to MAXR screens; every set has W worldlines and the must set",
      [t[0] for t in traj] == [14, 12, 10, 8] and traj[0][2] == "start" and all(why in ("converged", "cycle", "maxr") and 1 <= r <= fr.MAXR for _, _, why, r, _ in traj[1:])
      and all(len(K) == W and set(must) <= set(K) for W, K, *_ in traj))
got = [[W, K, why] for W, K, why, _, _ in traj]; json.dump(got, open(os.path.join(work, "chain_18q.json"), "w"))
ref_p = os.path.join(rc, "trunc", "tests", "frontier_chain_18q.json")
if os.path.exists(ref_p): ident("F6 chain trajectory equals the stored reference", got == json.load(open(ref_p)))
else: print(f"SKIP F6 reference (no {os.path.basename(ref_p)}; this run's trajectory is in {work}/chain_18q.json)", flush=True)
for W, K, why in got: print(f"  chain W{W}: {why}; {','.join(map(str, K))}", flush=True)
print("@@GATE_DONE@@", flush=True)
