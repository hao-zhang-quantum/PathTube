#!/usr/bin/env python3
"""Wilson line and doublon density of mpgpu dumps by exact node-by-node sampling (mp/ref/mp2_sample.py), for lattices too large for a dense
vector: S configurations from |psi|^2 of each dump. Per sample f = mean over pairs (hole i, doublon j) at Manhattan distance M of
sum_edges w Sz_a Sz_b, w = fraction of shortest paths through the edge; f = 0 without a pair (the definition of mp_measure.py).
Output rows: t, M, V_hd(M) = <f>, its standard error (20 blocks), n_d. The values belong to the normalized state of the dump: multiply by
Z2 from the engine's log for the raw estimator.
usage: python measure5x5.py PREFIX dt OUT [S seed]     reads PREFIX_sNNNN.bin; defaults S = 1e5, seed = 5
environment: PART (as the run), MS (default 3,4,5,6,7,8), L (side of the square lattice, default 5; L=4 to compare with measure_dumps.py)"""
import os, sys, glob, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "ref"))
from mp_nodes import NodeSet
from mp2_engine import MPEngine
from mp2_sample import sample
from mpgpu_read import read_dump
pre, dt, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
S = int(float(sys.argv[4])) if len(sys.argv) > 4 else 100000; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 5
Lx = Ly = int(os.environ.get("L", "5")); Ls = Lx * Ly; MS = [int(x) for x in os.environ.get("MS", "3,4,5,6,7,8").split(",")]
part = [[int(x) for x in c.split(",")] for c in os.environ["PART"].split(";")]
idx = lambda x, y: y * Lx + x
bonds = [(idx(x, y), idx(x + 1, y)) for y in range(Ly) for x in range(Lx - 1)] + [(idx(x, y), idx(x, y + 1)) for y in range(Ly - 1) for x in range(Lx)]
ns = NodeSet(Lx, Ly, part, bonds); eng = MPEngine(ns, 8.0)
def table(M):
    T_ = []
    for i in range(Ls):
        for j in range(Ls):
            xi, yi, xj, yj = i % Lx, i // Lx, j % Lx, j // Lx; nx, ny = abs(xj - xi), abs(yj - yi)
            if nx + ny != M: continue
            sx, sy = (xj > xi) - (xj < xi), (yj > yi) - (yj < yi); ew = {}; npath = 0
            for mk in range(1 << (nx + ny)):
                if bin(mk).count("1") != nx: continue
                npath += 1; x, y = xi, yi
                for st in range(nx + ny):
                    u = y * Lx + x
                    if (mk >> st) & 1: x += sx
                    else: y += sy
                    w = y * Lx + x; key = (min(u, w), max(u, w)); ew[key] = ew.get(key, 0) + 1
            T_.append((i, j, [(a, b, c / npath) for (a, b), c in ew.items()]))
    return T_
TAB = {M: table(M) for M in MS}
def fvals(ou, od):
    hole = (ou == 0) & (od == 0); dbl = (ou == 1) & (od == 1); sz = 0.5 * (ou - od); out_ = {}
    for M in MS:
        Sm = np.zeros(len(ou)); C = np.zeros(len(ou))
        for i, j, ed in TAB[M]:
            m = hole[:, i] & dbl[:, j]
            if not m.any(): continue
            Sm += m * sum(w * sz[:, a] * sz[:, b] for a, b, w in ed); C += m
        out_[M] = np.where(C > 0, Sm / np.maximum(C, 1), 0.0)
    return out_
rng = np.random.default_rng(seed)
with open(out, "w") as fo:
    fo.write(f"# measure5x5 {pre} S={S} seed={seed} part={part}\n# t\tM\tVf\terr_f\tn_d\n")
    for path in sorted(glob.glob(f"{pre}_s*.bin")):
        st = int(re.search(r"_s(\d+)\.bin$", path).group(1)); k, a, W = read_dump(path); eng.W = W
        sm = sample(eng, k, a / np.linalg.norm(a), S, rng)
        ou = np.zeros((S, Ls), int); od = np.zeros((S, Ls), int)
        for c, node in enumerate(part):
            for kk, s in enumerate(node): ou[:, s] = (sm[:, c] >> (2 * kk)) & 1; od[:, s] = (sm[:, c] >> (2 * kk + 1)) & 1
        nd = float(np.mean(np.sum(ou & od, 1)) / Ls); fv = fvals(ou, od)
        for M in MS:
            blk = [x.mean() for x in np.array_split(fv[M], 20)]
            fo.write(f"{st * dt:.4f}\t{M}\t{fv[M].mean():.8f}\t{np.std(blk) / np.sqrt(20):.8f}\t{nd:.6f}\n")
        fo.flush(); print(f"t={st * dt:.2f} n={k.size} N_up {ou.sum(1).mean():.2f} N_dn {od.sum(1).mean():.2f} n_d {nd:.5f}", flush=True)
