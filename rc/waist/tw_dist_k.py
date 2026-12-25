#!/usr/bin/env python3
"""Production driver of the waist engine: rule-D values C4 of truncated circuits (kept set of W worldlines) with the distributed
generalized-cut engine hgt_dist.py. This is what repro/65q_worldlines runs. One value at a time is computed by all ranks of one node
(rank HG_RANK of HG_NRANK, one GPU each; start one process per rank with the same settings).
A value = circuit k (CLIST or CIRC a:b), sign sample seed (SEED0 .. SEED0 + SIGNS - 1, the signs of wl21.Trunc), branch (0 = no insertion,
then NSAMP Pauli pairs of trunc21.pauli_pairs). The cut is hgt.plan at the even moment TCUT.
Output: rank 0 appends rows to OUT/values_U.tsv (a header line with all settings, then 14 tab-separated fields per value):
  n  W  k  seed  branch  F  R  U  se  X pairs  seconds  neg  signs  kept     U = mean over ordered replica pairs i != j of Re <w3_i|M|w3_j>,
  se = its jackknife error (R > 2, else nan), signs and kept = md5 prefixes of the sign table (after NEG) and of the kept set
Resume: rerun the same command. Finished values are skipped; an unfinished value continues in its work directory
WORKROOT/v<W>_<k>_<seed>_<branch>_<HG_RUNTAG>_<hash of the header, the output file and the waist seed>. An output file written with other
settings (engine knobs included), a value present twice, a cut-off row, and a directory whose value was finished and cleaned are refused.
usage: python -u tw_dist_k.py n W
env required: HGD (directory of the engine files, rc/waist), GCACHE or GZIP, TCUT, F (kept fraction per compression, m = F 2^W), R (replicas, >= 2),
     OUT, WORKROOT (fast disk)
env optional: HG_RANK, HG_NRANK, HG_RUN (run id, different for every start; default from Slurm),
     CLIST | CIRC (default 0:50), SIGNS (1), SEED0 (1000), NSAMP (2), ESEED (900000), DTYPE (c64), XP (cupy | numpy), GPU (0), HG_RUNTAG,
     KEPT (comma-separated kept worldlines, len = W; default wl21 residence order), GSIGN=1 (signs indexed by gate, wl21 gsign),
     NEG=1 (antithetic partner: every gate-indexed sign negated; needs GSIGN=1), KEPTFILE (lines 'k: w,w,...', a kept set per circuit;
     every circuit of the run needs one; not together with KEPT), ESEED_MODE (v2 default, or legacy; twd_meta.waist_seed),
     F=0 (no compression: the exact chain, so every replica is the exact w3 and U = C4; for gates), and the engine knobs of hg_dist3.py
Refusals (settings, KEPTFILE, header, rows) exit with twd_meta.REFUSE = 3. Needs twd_meta.py next to this file."""
import os, sys, time, glob, hashlib, numpy as np
sys.path.insert(0, os.environ["HGD"])
XP = os.environ.get("XP", "cupy")
if XP == "cupy":
    import cupy as xp; xp.cuda.Device(int(os.environ.get("GPU", "0"))).use()
else: xp = np
import hgt_dist as hd
from hgt import plan, Cut
from google_circ import load
from trunc21 import pauli_pairs
from wl21 import Trunc, worldlines
from wlc21 import wl_circuit, wl_pauli
import twd_meta as tm
import wl21, wlc21, trunc21, hgt, google_circ

def progress(d):
    if hd.complete(d, "X"): return 4.0
    if hd.complete(d, "S3"): return 3.0
    if hd.complete(d, "S2"): return 2.0
    sl = [int(p.rsplit("S2_", 1)[1].split("@")[0]) for p in glob.glob(os.path.join(d, "bar_S2_*@*"))]
    sl = [s for s in set(sl) if hd.complete(d, f"S2_{s}")]
    return 1.0 + max(sl) / 100 if sl else 0.0

def negate(T):
    """antithetic partner of a gate-indexed rule-D truncation: every sign negated, ops rebuilt"""
    T.gs = {g: -v for g, v in T.gs.items()}; T.cut, T.J, T.s = 0, [], []
    T.lo = T.ops(0, T.C["d"]); T.hi = T.ops(T.C["d"], len(T.C["moments"])); return T

def main():
    n, W = int(sys.argv[1]), int(sys.argv[2]); a, b = (int(x) for x in os.environ.get("CIRC", "0:50").split(":")); NS = int(os.environ.get("NSAMP", "2"))
    F = float(os.environ["F"]); R = int(os.environ["R"]); S = int(os.environ.get("SIGNS", 1)); S0 = int(os.environ.get("SEED0", 1000)); es = int(os.environ.get("ESEED", 900000))
    T_ = int(os.environ["TCUT"]); OUT = os.environ["OUT"]; root = os.environ["WORKROOT"]; tag = os.environ.get("HG_RUNTAG", "")
    KEPT = sorted(int(x) for x in os.environ["KEPT"].split(",")) if os.environ.get("KEPT") else None; GS = os.environ.get("GSIGN", "0") == "1"
    if KEPT is not None and not len(set(KEPT)) == len(KEPT) == W: tm.refuse(f"@@BAD_SETTING@@ KEPT has {len(KEPT)} entries, {len(set(KEPT))} distinct, W = {W}")
    if KEPT is not None and not all(0 <= w < n for w in KEPT): tm.refuse(f"@@BAD_SETTING@@ KEPT has worldlines outside 0..{n - 1}")
    NEG = os.environ.get("NEG", "0") == "1"
    if NEG and not GS: tm.refuse("@@BAD_SETTING@@ NEG=1 needs GSIGN=1 (the antithetic partner of a gate-indexed table)")
    if R < 2: tm.refuse(f"@@BAD_SETTING@@ R = {R}: U is the mean over replica pairs, R >= 2")
    mode = tm.check_mode(os.environ.get("ESEED_MODE", "v2")); kfp = os.environ.get("KEPTFILE", "")
    if kfp and KEPT is not None: tm.refuse("@@BAD_SETTING@@ KEPT and KEPTFILE together")
    ks = [int(x) for x in os.environ["CLIST"].split()] if os.environ.get("CLIST") else list(range(a, b))
    KF = tm.read_keptfile(kfp, W, ks, n) if kfp else {}; CC = {}
    for k in (ks if (KF or KEPT) else []):                         # every explicit set keeps the measurement and butterfly worldlines
        C = CC[k] = load(n, k); _, at = worldlines(C); must = {C["qm"]} | {at["L"][q] for q in C["bf"]}; K = KF.get(k, KEPT)
        if not must <= set(K): tm.refuse(f"@@BAD_SETTING@@ circuit {k}: kept set lacks the measurement/butterfly worldlines {sorted(must - set(K))}")
    dt = np.complex64 if os.environ.get("DTYPE", "c64") == "c64" else np.complex128; os.makedirs(root, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    outU = os.path.join(OUT, "values_U.tsv"); head = tm.header(n, W, T_, F, R, np.dtype(dt).name, es, hd.NR, KEPT, GS, NEG, kfp, mode, S0)
    if os.path.exists(outU): done = tm.check_resume(outU, head)        # every rank checks; the file appears whole (written then renamed)
    else:
        done = set()
        if hd.RANK == 0: open(outU + ".new", "w").write(head + "\n"); os.replace(outU + ".new", outU)
    hd.log(f"run {hd.RUN} tag {tag} circuits {ks} done {sorted(done)}; modules {tm.module_md5([hd, wl21, wlc21, trunc21, hgt, google_circ, tm])}")
    for k in ks:
        C = CC.pop(k) if k in CC else load(n, k); pp = [(None, None)] + pauli_pairs(n, k, NS)
        for seed in range(S0, S0 + S):
            if all((k, seed, br) in done for br in range(len(pp))): continue
            T = Trunc(C, W, seed, K=KF.get(k, KEPT), gsign=GS); T = negate(T) if NEG else T; Cw = wl_circuit(T); tau = plan(Cw, T_); hd.TAU = tau
            sh, kh = hashlib.md5(np.array(T.s, np.int8).tobytes()).hexdigest()[:8], hashlib.md5(','.join(map(str, T.K)).encode()).hexdigest()[:8]
            if hd.RANK == 0: print(f"circuit {k} seed {seed}: cut {T.cut}, cut surface at {T_}: {Cut(Cw, tau).sizes()}; signs {sh} kept {kh} neg {int(NEG)}", flush=True)
            for br, (P1, P2) in enumerate(pp):
                if (k, seed, br) in done: continue
                ws = tm.waist_seed(es, k, seed, S0, br, NEG, T.K, mode, n); work = os.path.join(root, f"v{W}_{k}_{seed}_{br}_{tag}_{tm.work_tag(head, k, seed, br, ws, outU)}"); t0 = time.time()
                if os.path.exists(os.path.join(work, tm.CLEANED)): tm.refuse(f"@@STALE_WORKDIR@@ {work} belongs to a value that was finished and cleaned, but {outU} has no row for it (rows deleted?); remove the directory to recompute")
                if hd.RANK == 0: print(f"value {k} {seed} {br}: work {work} (progress {progress(work) if os.path.isdir(work) else 0.0})", flush=True)
                X, info = hd.run(Cw, wl_pauli(T, P1), wl_pauli(T, P2), F * 2.0 ** W if F > 0 else None, R, ws, xp, dt, work); dtm = time.time() - t0
                hd.barrier(work, "xread")
                if hd.RANK == 0:
                    off = ~np.eye(R, dtype=bool); U = X[off].mean()
                    Uj = np.array([X[np.ix_(q, q)][~np.eye(R - 1, dtype=bool)].mean() for q in [[i for i in range(R) if i != r] for r in range(R)]]) if R > 2 else np.array([U])
                    se = np.sqrt((R - 1) / R * np.sum((Uj - Uj.mean()) ** 2)) if R > 2 else float("nan")
                    with open(outU, "a") as f: f.write(f"{n}\t{W}\t{k}\t{seed}\t{br}\t{F}\t{R}\t{U:.10e}\t{se:.4e}\t" + ",".join(f"{x:.8e}" for x in X[np.triu_indices(R, 1)]) + f"\t{dtm:.0f}\t{int(NEG)}\t{sh}\t{kh}\n")
                    print(f"circuit {k} seed {seed} branch {br} F {F}: U {U:+.6f}  kept2 {info['n2']} kept3 {info['n3']}  {dtm:.0f} s  stages {info['t']}  detail {info['tt']}", flush=True)
                    hd.cleanup(work); open(os.path.join(work, tm.CLEANED), "w").close()
    print(f"@@DONE@@ tw_dist rank {hd.RANK}", flush=True)
if __name__ == "__main__": main()
