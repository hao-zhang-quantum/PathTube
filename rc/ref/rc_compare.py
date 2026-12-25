#!/usr/bin/env python3
"""Compare truncation methods on Google's OTOC^(2) circuits at equal parameter count (dense reference implementation, CPU).
For each circuit k, NSAMP pairs of random Pauli strings are drawn from default_rng(4242 + k), identical for every method and for the exact
reference, so rho measures the method error only. off-diag = C4(no insertion) - mean over the samples; over the NCIRC circuits
rho = Pearson(method, exact) and SNR = 1 / sqrt(2 (1 - rho)). The methods are defined in rc_methods.py. One process per circuit.
usage: python rc_compare.py nq nproc      nq = 18, 23, 27, 31 or 36 (memory 2^nq amplitudes per branch and process, so 18 and 23 in practice)
env:   GZIP (circuit archive), NSAMP (20), NCIRC (50), METHODS (comma list; default pt_block,pt_layer,pt_rmid,mps), PT_M (kept amplitudes, comma
       list), MPS_CHI (bond dimensions, comma list), RS (4, random subsets of pt_rmid), W (3, weight of the observable term of pt_pfno_B),
       QUIMB_PATH (directory of quimb, if not importable), TSV (output table: circuit, published, C4_*, off_*, kept_* per method)"""
import os, sys, glob, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")   # fixed summation order
import numpy as np
from multiprocessing import Pool
from rc_circuits import load, published_offdiag
import rc_linalg
from rc_linalg import pear, snr, mps_params
from rc_methods import run_pt, run_pf, run_pf_b, run_mps, W_SEL
VERSION = "pathtube-dev2.0.1"                                    # names the fixed numbers of gate G6, tests/fixed_numbers_<VERSION>.json
def src_md5():                                                       # md5 of the concatenated module sources (sorted names)
    h = hashlib.md5(); d = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(d, "rc_*.py"))): h.update(open(f, "rb").read())
    return h.hexdigest()

NSAMP = int(os.environ.get("NSAMP", "20")); RS = int(os.environ.get("RS", "4"))
METHODS = os.environ.get("METHODS", "pt_block,pt_layer,pt_rmid,mps").split(",")
def task(a):
    nq, k, PT_M, MPS_CHI = a; C = load(nq, k); rng = np.random.default_rng(4242 + k)
    strings = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(NSAMP)]; out = {}
    def put(tag, vals):
        out[f"C4_{tag}"] = vals[0]; out[f"off_{tag}"] = vals[0] - float(np.mean(vals[1:]))
        if tag != "exact": out[f"kept_{tag}"] = rc_linalg.KEPT[0]          # largest kept/m over this method's truncations
        rc_linalg.KEPT[0] = 0.0
    rc_linalg.KEPT[0] = 0.0; put("exact", run_pt(C, strings, 1 << C["n"], "block"))
    for meth in METHODS:
        if meth == "pt_rmid":
            for m in PT_M: put(f"pt_rmid_{m}", list(np.mean([run_pt(C, strings, m, "rmid", seed=7919 * k + r) for r in range(RS)], axis=0)))
        elif meth == "pt_pfno_B":
            for m in PT_M: put(f"{meth}_{m}", run_pf_b(C, strings, m))
        elif meth in ("pt_layer_pf", "pt_layer_pfno"):
            for m in PT_M: put(f"{meth}_{m}", run_pf(C, strings, m, meth == "pt_layer_pfno"))
        elif meth.startswith("pt_"):
            for m in PT_M: put(f"{meth}_{m}", run_pt(C, strings, m, meth[3:]))
        elif meth == "mps":
            for chi in MPS_CHI: put(f"mps_{chi}", run_mps(C, strings, chi))
        else: raise ValueError(f"unknown method {meth}")
    return k, C["n"], out

if __name__ == "__main__":
    nq, nproc = int(sys.argv[1]), int(sys.argv[2]); NC = int(os.environ.get("NCIRC", "50"))
    PT_M = [int(float(x)) for x in os.environ.get("PT_M", "1000,4000,16000").split(",")]
    MPS_CHI = [int(x) for x in os.environ.get("MPS_CHI", "8,16,32,64").split(",")]
    print(f"# {VERSION} src_md5 {src_md5()} numpy {np.__version__} threads {os.environ['OMP_NUM_THREADS']} W {W_SEL}", flush=True)
    print(f"# rc_compare {nq}q circuits {NC} NSAMP {NSAMP} METHODS {METHODS} PT_M {PT_M} MPS_CHI {MPS_CHI} RS {RS}", flush=True)
    with Pool(nproc) as pool: res = pool.map(task, [(nq, k, PT_M, MPS_CHI) for k in range(NC)])
    n = res[0][1]; keys = list(res[0][2].keys()); pub = published_offdiag(nq)[:NC]
    if os.environ.get("TSV"):
        with open(os.environ["TSV"], "w") as f:
            f.write("circuit\tpublished\t" + "\t".join(keys) + "\n")
            for (k, _, o), p in zip(res, pub): f.write(f"{k}\t{p:.12e}\t" + "\t".join(f"{o[x]:.12e}" for x in keys) + "\n")
    ex = np.array([o["off_exact"] for _, _, o in res])
    print(f"  dim 2^{n}; off exact mean {ex.mean():+.4f} sd {ex.std():.4f}; corr(exact, published) {pear(ex, pub):.4f}")
    for q in ("C4", "off"):
        E = np.array([o[f"{q}_exact"] for _, _, o in res]); print(f"  {q}:")
        for key in keys:
            if not key.startswith(q + "_") or key.endswith("exact"): continue
            tag = key[len(q) + 1:]; Y = np.array([o[key] for _, _, o in res]); r = pear(E, Y)
            s = np.dot(Y, E) / np.dot(E, E) if np.dot(E, E) > 0 else 0; ns = np.std(Y - s * E) / abs(s * E.std()) if s != 0 else np.inf
            par = mps_params(n, int(tag.split("_")[1])) if tag.startswith("mps") else int(tag.split("_")[-1])
            print(f"    {tag:16s} params {par:>9d} ({par / (1 << n):7.2%})  rho {r:+.3f}  SNR {snr(r):.2f}  N/S {ns:8.2f}", flush=True)
    kk = [k for k in keys if k.startswith("kept_")]
    if kk: print("  kept/m (max over circuits; > 1 = ties at the threshold kept): " + ", ".join(f"{k[5:]} {max(o[k] for _, _, o in res):.3f}" for k in kk))
    print("# done", flush=True)
