#!/usr/bin/env python3
"""Exact Wilson line and doublon density of 4x4 mpgpu dumps: each PREFIX_sNNNN.bin -> dense sector vector through the Frame of the same
partition -> <f_M> (M = 3..6) and n_d. Only for the sector with 7 up and 7 down electrons. The values belong to the normalized state of the
dump; the third column (lost weight) is nan, because Z2 is only in the engine's log.
usage: python measure_dumps.py PART PREFIX dt OUT    PART = name of a partition in frame4x4.PARTS (plaq = the four 2x2 plaquettes)
environment: FTAB_DIR = directory with the Wilson tables ftab64_4x4_N7_M{3,4,5,6}.npy, which mp/ref/run_mp.py writes on its first 4x4 run"""
import os, sys, glob, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "ref"))
from frame4x4 import Frame, PARTS, Lx, Ly, Ls, N, bonds
from mp_nodes import NodeSet
from mp_measure import doublon_density
from mpgpu_read import read_dump
part, pre, dt, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
fr = Frame(PARTS[part]); ns = NodeSet(Lx, Ly, PARTS[part], bonds); nS = fr.bm.nS
tdir = os.environ.get("FTAB_DIR", "."); Ms = (3, 4, 5, 6); F = {M: np.load(os.path.join(tdir, f"ftab64_4x4_N{N}_M{M}.npy")) for M in Ms}
ndv = doublon_density(Lx, Ly, fr.bm.strs)
def entry_of(keys):
    L = ns.unpack(keys); o = np.zeros(keys.size, np.int64)
    for c in range(len(ns.nodes)): o |= fr.bm.occbits[c][L[:, c]]
    return fr.bm.rank[o & ((1 << Ls) - 1)] * nS + fr.bm.rank[o >> Ls]
with open(out, "w") as fo:
    fo.write(f"# measure_dumps {pre} part={part} dt={dt}\n# t\tkept\tlost(1-Z2)\t" + "\t".join(f"f{M}" for M in Ms) + "\tn_d\n")
    for path in sorted(glob.glob(f"{pre}_s*.bin")):
        st = int(re.search(r"_s(\d+)\.bin$", path).group(1)); k, a, W = read_dump(path)
        chi = np.zeros(nS * nS, complex); chi[entry_of(k)] = a; psi = fr.rotate(chi, W, inverse=True) * fr.sign
        p = np.abs(psi) ** 2; p /= p.sum()
        fo.write(f"{st * dt:.4f}\t{k.size}\tnan\t" + "\t".join(f"{float(p @ F[M]):.8f}" for M in Ms) + f"\t{float(p @ ndv):.8f}\n"); fo.flush()
        print(f"t={st * dt:.2f} n={k.size}", flush=True)
