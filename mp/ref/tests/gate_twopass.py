#!/usr/bin/env python3
"""Gate 5 of the plaquette reference (two-pass rule) on the 3x4 test system, full space (no truncation):
 (5a) gather_on_keys is the transpose of to_dense: <dense, to_dense(k, a)> = <gather(dense) on k, a> for random a and a random dense
 (5b) step(-dt) is the adjoint of step(+dt): step(step(x, dt), -dt) = x to the Taylor remainder (< 1e-9)
 (5c) adjoint identity with every step a source: Re<chi_k|psi_k> = sum_{j >= k} <F>_j at every k in mode "plain", 0 in mode "engine"
usage: python gate_twopass.py     (exit 0 = PASS)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)   # sw_common.py (3x4 exact reference) lives next to the gates
sys.argv = [sys.argv[0], "8"]
import sw_common as E
from mp_nodes import NodeSet, vbs_local_vectors
from mp_evolve import NodeBasis, step, product_state
from mp_measure import BareMap
from mp_twopass import two_pass
ok = True
def check(name, cond, msg):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}", flush=True)
NODES = [[E.idx(*a), E.idx(*b)] for a, b in E.DIM] + [[E.idx(*h)] for h in E.HOLES]
ns = NodeSet(E.Lx, E.Ly, NODES, E.bonds); nb = NodeBasis(ns, 8.0); bm = BareMap(ns, E.NU, E.ND)
rng = np.random.default_rng(7)
k0, a0 = product_state(nb, vbs_local_vectors(ns))
kf, af, _ = step(nb, k0, a0, 0.3, None, order=8)              # a state with a broad support to test on
kf, af, _ = step(nb, kf, af, 0.3, None, order=8)
ar = rng.normal(size=kf.size) + 1j * rng.normal(size=kf.size); dr = rng.normal(size=bm.nS ** 2) + 1j * rng.normal(size=bm.nS ** 2)
lhs = np.vdot(dr, bm.to_dense(nb, kf, ar)); rhs = np.vdot(bm.gather_on_keys(nb, dr, kf), ar)
check("5a transpose", abs(lhs - rhs) / abs(lhs) < 1e-12, f"<d, to_dense(a)> {lhs:.6f}, <gather(d), a> {rhs:.6f}, support {kf.size}")
k1, a1, _ = step(nb, kf, af, 0.01, None, order=6); k2, a2, _ = step(nb, k1, a1, -0.01, None, order=6, normalize=False)
x = bm.to_dense(nb, k2, a2) - bm.to_dense(nb, kf, af / np.sqrt(np.vdot(af, af).real))
check("5b adjoint step", np.linalg.norm(x) < 1e-9, f"|S(-dt) S(dt) x - x| = {np.linalg.norm(x):.1e}")
from mp_measure import wilson_tables
F = E.F[3]; G = wilson_tables(E.Lx, E.Ly, bm.strs, (3,), return_g=True)[1][3]; N = 6; dt = 0.01
traj = []; k, a = k0, a0
for s in range(N): k, a, _ = step(nb, k, a, dt, None, 6); traj.append((k, a))
dens = [bm.to_dense(nb, *x) for x in traj]; pF = [np.real(np.vdot(d, F * d)) for d in dens]; pG = [np.real(np.vdot(d, G * d)) for d in dens]
for mode in ("plain", "engine"):
    chis = two_pass(nb, bm, F, G, k0, a0, dt, N, None, 6, None, 3.0, mode=mode, log=lambda s: None)
    # plain: sources F psi_j -> Re<chi_k|psi_k> = sum_{j>=k} <F>_j ; engine: sources (F - V_j G) psi_j with V_j = <F>_j/<G>_j -> 0
    want = [sum(pF[kk - 1:]) if mode == "plain" else 0.0 for kk in range(1, N + 1)]
    dev = max(abs(np.real(np.vdot(bm.to_dense(nb, *chis[kk]), dens[kk - 1])) - want[kk - 1]) for kk in range(1, N + 1))
    nrm = min(np.linalg.norm(chis[kk][1]) for kk in range(1, N + 1))
    check(f"5c adjoint identity ({mode})", dev < 1e-9 and nrm > 1e-3, f"max_k |Re<chi_k|psi_k> - expected| = {dev:.1e}, min |chi_k| = {nrm:.2e}, {N} steps")
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
