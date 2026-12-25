#!/usr/bin/env python3
"""Gate 1 (fermion signs) of the plaquette reference: for EVERY lattice bond and spin of the 3x4 test system, the hop c+_a c_b built from
mp_nodes (node-local matrices + node parities between, on the node-contiguous order) equals the site-ordered sparse operator with
independently coded signs, applied to a generic state (generated with sw_common.py).
Negative control: dropping the parity factors of the nodes between must fail for at least one bond.
usage: python gate_signs.py      (exit 0 = PASS)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)   # sw_common.py (3x4 exact reference) lives next to the gates
sys.argv = [sys.argv[0], "8"]
from sw_common import Lx, Ly, Ls, strs, nS, pos, pc, psi0, bonds, DIM, HOLES, idx, Tc
from scipy.sparse.linalg import expm_multiply
import scipy.sparse as sp
from mp_nodes import NodeSet, local_create
NODES = [[idx(*a), idx(*b)] for a, b in DIM] + [[idx(*h)] for h in HOLES]
ns = NodeSet(Lx, Ly, NODES, bonds)
# site-ordered basis -> (node tensor index, reorder sign)
sgn = np.empty(nS * nS); flat = np.empty(nS * nS, np.int64)
for iu, su in enumerate(strs):
    for jd, sd in enumerate(strs):
        locs = ns.local_of_bare(su, sd); f = 0
        for b, d in zip(locs, ns.dims): f = f * d + b
        flat[iu * nS + jd] = f; sgn[iu * nS + jd] = ns.reorder_sign(su, sd)
def to_t(v):
    T = np.zeros(int(np.prod(ns.dims)), complex); T[flat] = sgn * v; return T.reshape(ns.dims)
def from_t(T): return sgn * T.reshape(-1)[flat]
def apply_node(T, c, M):
    return np.moveaxis(np.tensordot(M, T, axes=([1], [c])), 0, c)
def site_hop(a, b, spin):                                 # c+_{a,spin} c_{b,spin} in the site order, independent signs
    r, c_, v = [], [], []
    for iu, su in enumerate(strs):
        for jd, sd in enumerate(strs):
            s = su if spin == 0 else sd
            if (s >> b) & 1 and not (s >> a) & 1:
                s2 = s ^ (1 << b); s2 |= 1 << a
                lo, hi = min(a, b), max(a, b); sg = (-1) ** pc(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)))
                k2 = pos[s2] * nS + jd if spin == 0 else iu * nS + pos[s2]   # a bilinear: the up string of a dn pair cancels
                r.append(k2); c_.append(iu * nS + jd); v.append(float(sg))
    return sp.csr_matrix((v, (r, c_)), shape=(nS * nS, nS * nS))
x0 = expm_multiply(Tc.tocsr() * 0.07 * 1j, psi0.astype(complex)); x0 /= np.linalg.norm(x0)
res, neg = [], []
for a, b in bonds:
    for (p, q) in ((a, b), (b, a)):
        for spin in (0, 1):
            ref = site_hop(p, q, spin) @ x0; T = to_t(x0)
            if ns.node_of[p] == ns.node_of[q]:
                c = ns.node_of[p]; node = ns.nodes[c]
                M = local_create(node, node.index(p), spin) @ local_create(node, node.index(q), spin).T
                got = from_t(apply_node(T, c, M)); bad = None
            else:
                ca, Ma, cb, Mb, between = ns.hop_factors(p, q, spin)
                Tg = apply_node(apply_node(T, ca, Ma), cb, Mb); Tn = Tg
                for k in between: Tg = apply_node(Tg, k, np.diag(ns.parity[k]))
                got = from_t(Tg); bad = from_t(Tn) if between else None
            res.append(((p, q, spin), np.linalg.norm(got - ref), np.linalg.norm(ref)))
            if bad is not None: neg.append(np.linalg.norm(bad - ref))
worst = max(r[1] for r in res); moved = min(r[2] for r in res)
print(f"gate_signs: {len(res)} hops (all bonds x both directions x both spins), max |node route - site route| = {worst:.2e}, "
      f"min |c+c x0| = {moved:.2e}; negative control (between-parities dropped) on {len(neg)} hops: max diff {max(neg):.2e}")
ok = worst < 1e-12 and moved > 1e-3 and len(neg) > 0 and max(neg) > 1e-2
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
