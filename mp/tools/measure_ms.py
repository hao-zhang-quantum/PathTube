#!/usr/bin/env python3
"""Exact one-node observables of mpgpu dumps from the node reduced density matrices (any lattice, no dense vector, no sampling):
staggered magnetization M_s = sum_i eps_i <n_i,up - n_i,dn> / Ls (eps = +1 on x + y even) and the doublon density
n_d = sum_i <n_i,up n_i,dn> / Ls. Per node c and block q: rho_b = W rho W^dag on the block's local bare indices, with
rho[j, j'] = sum_rest x_j conj(x_j') as in mp2_engine.rdm_rotations; <A> = Tr(A rho_b) for A diagonal in the local bare basis.
Output rows: t, kept, M_s, n_d, trace_dev (largest |Tr rho - 1| over the nodes). The values belong to the normalized state of the dump:
multiply by Z2 from the engine's log for the raw estimator. Gate M2 checks both against the dense 4x4 vector.
usage: python measure_ms.py Lx Ly PREFIX dt OUT    env PART (as the run)"""
import os, sys, glob, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "ref"))
from mp_nodes import NodeSet
from mp2_engine import blocks_of
from mpgpu_read import read_dump
Lx, Ly, pre, dt, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5]
Ls = Lx * Ly; part = [[int(x) for x in c.split(",")] for c in os.environ["PART"].split(";")]
idx = lambda x, y: y * Lx + x
bonds = [(idx(x, y), idx(x + 1, y)) for y in range(Ly) for x in range(Lx - 1)] + [(idx(x, y), idx(x, y + 1)) for y in range(Ly - 1) for x in range(Lx)]
ns = NodeSet(Lx, Ly, part, bonds); eps = np.array([1.0 if (s % Lx + s // Lx) % 2 == 0 else -1.0 for s in range(Ls)])
blocks = [blocks_of(c) for c in ns.nodes]
pos = []
for c, bl in zip(ns.nodes, blocks):
    po = np.empty(4 ** len(c), np.int64)
    for q, ix in bl.items():
        for j, b in enumerate(ix): po[b] = j
    pos.append(po)
def node_diag(keys, amps, W, c):
    """diagonal of the node rdm on the local bare indices (length 4^|c|)"""
    L = (keys >> ns.shift[c]) & ((1 << ns.bits[c]) - 1); rest = keys & ~np.int64(((1 << ns.bits[c]) - 1) << ns.shift[c])
    dg = np.zeros(4 ** len(ns.nodes[c]))
    for q, ix in blocks[c].items():
        sel = np.flatnonzero(np.isin(L, ix))
        if sel.size == 0: continue
        u, g = np.unique(rest[sel], return_inverse=True); X = np.zeros((u.size, len(ix)), complex); X[g, pos[c][L[sel]]] = amps[sel]
        Wq = W[c][q]; rho_b = Wq @ (X.T @ X.conj()) @ Wq.conj().T; dg[ix] = np.real(np.diag(rho_b))
    return dg
with open(out, "w") as fo:
    fo.write(f"# measure_ms {pre} {Lx}x{Ly} part={part}\n# t\tkept\tM_s\tn_d\ttrace_dev\n")
    for path in sorted(glob.glob(f"{pre}_s*.bin")):
        st = int(re.search(r"_s(\d+)\.bin$", path).group(1)); k, a, W = read_dump(path); a = a / np.linalg.norm(a)
        ms = nd = 0.0; tr = 0.0
        for c, node in enumerate(ns.nodes):
            dg = node_diag(k, a, W, c); b = np.arange(dg.size); tr = max(tr, abs(dg.sum() - 1.0))
            for kk, s in enumerate(node):
                nu, ndn = (b >> 2 * kk) & 1, (b >> 2 * kk + 1) & 1
                ms += eps[s] * np.dot(dg, nu - ndn); nd += np.dot(dg, nu & ndn)
        fo.write(f"{st * dt:.4f}\t{k.size}\t{ms / Ls:.17g}\t{nd / Ls:.17g}\t{tr:.1e}\n"); fo.flush()   # full precision: gate M2 compares to 1e-12
        print(f"t={st * dt:.2f} n={k.size} M_s={ms / Ls:.6f} n_d={nd / Ls:.6f} trace_dev={tr:.1e}", flush=True)
