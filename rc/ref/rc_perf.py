#!/usr/bin/env python3
"""Timing of the reference methods on one circuit: one branch = one C4 evaluation, i.e. 1/21 of a circuit's work at NSAMP = 20; single process, one
BLAS thread. Prints seconds per branch, C4 and the peak resident memory of the process so far (the ru_maxrss unit is taken as kB, as on Linux).
usage: python rc_perf.py nq k item [item ...]     item = method:parameter with method exact, pt_layer, pt_block, pfno, pfnoB or mps,
       e.g. exact:0 pt_layer:10000 pfno:40000 pfnoB:40000 mps:64          env: GZIP, QUIMB_PATH (mps)"""
import os, sys, time, resource
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import numpy as np
from rc_circuits import load
from rc_methods import run_pt, run_pf, run_pf_b, run_mps
from rc_compare import VERSION, src_md5
nq, k = int(sys.argv[1]), int(sys.argv[2]); C = load(nq, k); N = 1 << C["n"]; S = [None]
print(f"# {VERSION} src_md5 {src_md5()} numpy {np.__version__}; {nq}q circuit {k}, one branch (no insertion)")
for it in sys.argv[3:]:
    meth, p = it.split(":"); p = int(float(p)); t = time.perf_counter()
    if meth == "exact": v = run_pt(C, S, N, "block")
    elif meth in ("pt_layer", "pt_block"): v = run_pt(C, S, p, meth[3:])
    elif meth == "pfno": v = run_pf(C, S, p, True)
    elif meth == "pfnoB": v = run_pf_b(C, S, p)
    elif meth == "mps": v = run_mps(C, S, p)
    dt = time.perf_counter() - t; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"  {meth:8s} {p:>9d} ({p / N:6.1%})  {dt:8.1f} s/branch   C4 {v[0]:+.6f}   peak RSS {rss:.2f} GB", flush=True)
