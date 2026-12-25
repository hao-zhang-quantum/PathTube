#!/usr/bin/env python3
"""Gates 2 to 4 of the plaquette reference on a 3x4 test system (exact reference: sw_common.py, independent code):
 (3) maps: site-ordered psi0 -> node basis -> site-ordered is the identity; the product state built node by node equals psi0 up to a
     global phase (it has 32 configurations in the fixed node basis at U = 8).
 (2a) operator: (H0 + V) applied in the node basis equals the site-ordered H of sw_common on a generic state.
 (2b) integrator: full space (no truncation), t = 0.05 with dt = 0.01 and 0.005 against expm_multiply; the error must fall ~4x (Strang).
 (4) observables: wilson_tables / doublon_density on 3x4 equal sw_common's tables.
usage: python gate_ops.py U     (exit 0 = PASS)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); Uval = sys.argv[1] if len(sys.argv) > 1 else "8"
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)   # sw_common.py (3x4 exact reference) lives next to the gates
sys.argv = [sys.argv[0], Uval]
import sw_common as E
from scipy.sparse.linalg import expm_multiply
from mp_nodes import NodeSet, vbs_local_vectors
from mp_evolve import NodeBasis, apply_V, step, product_state, merge
from mp_measure import BareMap, wilson_tables, doublon_density
U = float(Uval); ok = True
def check(name, cond, msg):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}", flush=True)
NODES = [[E.idx(*a), E.idx(*b)] for a, b in E.DIM] + [[E.idx(*h)] for h in E.HOLES]
ns = NodeSet(E.Lx, E.Ly, NODES, E.bonds); nb = NodeBasis(ns, U); bm = BareMap(ns, E.NU, E.ND)
assert np.array_equal(bm.strs, np.array(E.strs))
psi0 = E.psi0.astype(complex)
# (3) maps
k0, a0 = bm.node_basis_of_dense(nb, psi0, tol=1e-15); back = bm.to_dense(nb, k0, a0)
check("3a round trip", np.linalg.norm(back - psi0) < 1e-12, f"|site -> node -> site - psi0| = {np.linalg.norm(back - psi0):.1e}")
kp, ap = product_state(nb, vbs_local_vectors(ns))
ov = abs(np.vdot(bm.to_dense(nb, kp, ap), psi0))
check("3b product state", abs(ov - 1) < 1e-12, f"|<product|psi0>| = {ov:.15f}, configurations {kp.size} (U = 8 readout: 32)")
# (2a) operator identity on a generic state
x = expm_multiply(E.H * (-0.3j), psi0); kx, ax = bm.node_basis_of_dense(nb, x, tol=0.0)
kv, av = apply_V(nb, kx, ax); L = ns.unpack(kx); kh, ah = merge(np.concatenate([kx, kv]), np.concatenate([ax * nb.energy_diag(L), av]))
Hx = bm.to_dense(nb, kh, ah); ref = E.H @ x
check("2a H identity", np.linalg.norm(Hx - ref) / np.linalg.norm(ref) < 1e-12, f"|(H0+V)x - H x| / |H x| = {np.linalg.norm(Hx - ref) / np.linalg.norm(ref):.1e}")
# (2b) integrator, full space
ex = expm_multiply(E.H * (-0.05j), psi0); errs = []
for dt in (0.01, 0.005):
    k, a = kp, ap * (np.vdot(bm.to_dense(nb, kp, ap), psi0) / ov)        # same global phase as psi0
    for _ in range(int(round(0.05 / dt))): k, a, lost = step(nb, k, a, dt, m=None, order=4)
    errs.append(np.linalg.norm(bm.to_dense(nb, k, a) - ex))
check("2b integrator", errs[0] < 1e-4 and 3.0 < errs[0] / errs[1] < 5.0, f"|psi - exact| at t = 0.05: dt 0.01 {errs[0]:.2e}, dt 0.005 {errs[1]:.2e}, ratio {errs[0] / errs[1]:.2f}")
# (4) observables
F = wilson_tables(E.Lx, E.Ly, bm.strs, (3, 4), dtype=np.float64); nd = doublon_density(E.Lx, E.Ly, bm.strs)
d3, d4 = np.max(np.abs(F[3] - E.F[3])), np.max(np.abs(F[4] - E.F[4])); dd = np.max(np.abs(nd - E.Dcnt / E.Ls))
check("4 observables", max(d3, d4, dd) < 1e-12, f"max |f3 - ref| {d3:.1e}, |f4 - ref| {d4:.1e}, |n_d - ref| {dd:.1e}")
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
