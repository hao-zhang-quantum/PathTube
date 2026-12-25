#!/usr/bin/env python3
"""GPU gates T5 and W5 of run_gates.sh: explicit kept sets, antithetic partners, resume and refusals of the two production routes (the direct
state vector flip21.py and the waist driver tw_dist_k.py) on small circuits. One line per check, parsed by check_gates.py:
  WL <name>: identical True|False          WL <name>: max |diff| <x> over <n> values
  T5  flip21 run with KEPT, 23q W 14, circuit 0, two gate-indexed sign seeds, c128:
      KEPT = the residence set gives exactly the default run (c4, off per sample, cut count) and records kept_set; a swapped set is
      recorded, cut as wl21.Trunc counts it, and changes off; a rerun into the same file skips, other settings there are refused
  W5  tw_dist_k.py with F = 0 (no compression: the exact chain, U = C4), 23q W 18, circuits 0 and 1 with different kept sets given by
      KEPTFILE, seed 1000, NEG 0 and 1, c128, one rank: every U equals flip21's direct state vector with the same KEPT and NEG
      (<= 1e-10, as TW1); NEG changes C4; rows carry neg and the kept hash; a resume with other settings is refused, the same settings
      skip every value; a value killed in stage 3 (HG_DIE_AT=s3r0) resumes from its stage markers under a new run id and gives the same
      U; with compression (F = 0.2, R = 2, circuit 0) a value killed after stage 3 replica 0 or after its cross part resumes to the U of
      an uninterrupted run with the same waist seed (<= 1e-12); refusals (exit 3): a KEPTFILE without a line for a circuit of the run,
      KEPT with KEPTFILE, an unknown ESEED_MODE, a cut-off row, a finished and cleaned work directory whose row was deleted
Every section starts from an empty WORK/<section> and checks that its first runs computed (no stale output can pass).
usage: python wl_gates.py T5|W5 PYG RC WORK      (PYG = python with cupy, RC = the rc directory; env from run_gates.sh: GZIP, GPU, HGD, PT_UNITS,
       PYTHONPATH)"""
import sys, os, json, hashlib, shutil, subprocess, numpy as np
sec, PYG, rc, work = sys.argv[1:5]; work = os.path.join(work, sec); shutil.rmtree(work, ignore_errors=True); assert not os.path.exists(work), f"could not clear {work}"
sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc"), os.path.join(rc, "waist")]
from google_circ import load
from wl21 import Trunc, worldlines
os.makedirs(work, exist_ok=True); NRUN = [0]

def ident(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape, (name, a.shape, b.shape)
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)
def sh(env, *args):
    """run PYG args with env added; output to a file in WORK (not echoed: expected refusals print tracebacks) -> (code, text)"""
    NRUN[0] += 1; log = os.path.join(work, f"{sec}_{NRUN[0]:02d}.log"); e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    if "OUT" in env: os.makedirs(env["OUT"], exist_ok=True)          # flip21 run does not create OUT
    with open(log, "w") as f: code = subprocess.run([PYG, *map(str, args)], env=e, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = open(log).read(); print(f"run {NRUN[0]:02d}: exit {code}, {' '.join(map(str, args[1:]))}  ({os.path.basename(log)})", flush=True); return code, txt
def recs(out): return [json.loads(l) for l in open(os.path.join(out, "vals.jsonl"))]
def swapped(C, W):
    """residence kept set with its least resident removable worldline exchanged for the most resident dropped one"""
    T = Trunc(C, W, 0); K, res = list(T.K), T.res; _, at = worldlines(C); must = {C["qm"]} | {at["L"][q] for q in C["bf"]}
    out_ = min((w for w in K if w not in must), key=lambda w: (res[w], w)); in_ = max((w for w in range(C["n"]) if w not in K), key=lambda w: (res[w], -w))
    return sorted(set(K) - {out_} | {in_}), sorted(K)
flip = os.path.join(rc, "trunc", "flip21.py"); twd = os.path.join(rc, "waist", "tw_dist_k.py")
base = dict(DT="c128", NP=2, LAM=0.0, FLIP="mf", LINKS="xz", SEED0=1000)

if sec == "T5":
    n, W = 23, 14; Ks, K0 = swapped(load(n, 0), W)
    oa, ob, oc = (os.path.join(work, f"t5{x}") for x in "abc")
    ca, ta = sh(dict(base, OUT=oa, SIGNS=2), flip, "run", n, W, 0, 1)
    cb, tb = sh(dict(base, OUT=ob, SIGNS=2, KEPT=",".join(map(str, K0))), flip, "run", n, W, 0, 1)
    cc, tc = sh(dict(base, OUT=oc, SIGNS=2, KEPT=",".join(map(str, Ks))), flip, "run", n, W, 0, 1)
    ident("T5 three flip21 runs exit 0 and computed (nothing skipped)", ca == cb == cc == 0 and not any("skipped" in t for t in (ta, tb, tc)))
    A, B, Cs = recs(oa), recs(ob), recs(oc)
    diff("T5 KEPT=residence c4 vs default", [r["c4"] for r in B], [r["c4"] for r in A])
    diff("T5 KEPT=residence off_per_sample vs default", [r["off_per_sample"] for r in B], [r["off_per_sample"] for r in A])
    ident("T5 KEPT=residence cut count and kept_set", [r["removed"] for r in B] == [r["removed"] for r in A] and all(r["kept_set"] == K0 for r in A + B))
    ident("T5 swapped set recorded", all(r["kept_set"] == Ks for r in Cs))
    ident("T5 swapped set cut count = wl21.Trunc", [r["removed"] for r in Cs] == [Trunc(load(n, r["k"]), W, 0, K=Ks, gsign=True).cut for r in Cs])
    ident("T5 swapped set changes off (>= 1e-6)", max(abs(x - y) for r, q in zip(Cs, A) for x, y in zip(r["off_per_sample"], q["off_per_sample"])) >= 1e-6)
    cd, td = sh(dict(base, OUT=oa, SIGNS=2), flip, "run", n, W, 0, 1)
    ident("T5 rerun into the same file skips (exit 0, still 1 record)", cd == 0 and "skipped" in td and len(recs(oa)) == 1)
    ce, te = sh(dict(base, OUT=oa, SIGNS=2, NEG=1), flip, "run", n, W, 0, 1)
    ident("T5 other settings in the same file refused (exit 3, field named)", ce == 3 and "@@SETTINGS_MISMATCH@@" in te and "neg: file 0, this run 1" in te and len(recs(oa)) == 1)

if sec == "W5":
    n, W = 23, 18; KA = sorted(Trunc(load(n, 0), W, 0).K); KB, _ = swapped(load(n, 1), W); kf = os.path.join(work, "w5_keptfile.txt")
    open(kf, "w").write(f"# W5\n0: {','.join(map(str, KA))}\n1: {','.join(map(str, KB))}\n")
    ref = {}
    for neg in (0, 1):
        for k, K in ((0, KA), (1, KB)):
            o = os.path.join(work, f"w5f_{neg}_{k}"); c, _ = sh(dict(base, OUT=o, SIGNS=1, NEG=neg, KEPT=",".join(map(str, K))), flip, "run", n, W, k, k + 1)
            r = recs(o); assert c == 0 and len(r) == 1 and r[0]["kept_set"] == K, f"W5 reference flip21 run neg {neg} k {k} failed"; ref[(neg, k)] = r[0]["c4"]
    E = dict(F=0, R=2, TCUT=18, NSAMP=2, SIGNS=1, SEED0=1000, GSIGN=1, DTYPE="c128", KEPTFILE=kf, CLIST="0 1", HG_RANK=0, HG_NRANK=1,
             HG_RUN=f"wl{os.getpid()}", HG_RUNTAG="w5", WORKROOT=os.path.join(work, "w5work"), W1F16=0, PHASE16=0, FUSE=0, W1SLICES=2)
    U = {}
    for neg in (0, 1):
        o = os.path.join(work, f"w5w_{neg}"); c, t = sh(dict(E, NEG=neg, OUT=o), twd, n, W)
        rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(o, "values_U.tsv")) if not l.startswith("#")]
        ident(f"W5 NEG {neg} driver exit 0, computed, 6 rows of 14 fields", c == 0 and "value 0 1000 0: work" in t and len(rows) == 6 and all(len(r) == 14 for r in rows))
        for r in rows: U[(neg, int(r[2]), int(r[4]))] = (float(r[7]), r[11:])
        diff(f"W5 NEG {neg} exact waist driver vs direct state vector", [U[(neg, k, b)][0] for k in (0, 1) for b in range(3)], [ref[(neg, k)][b] for k in (0, 1) for b in range(3)])
        kh = {0: hashlib.md5(",".join(map(str, KA)).encode()).hexdigest()[:8], 1: hashlib.md5(",".join(map(str, KB)).encode()).hexdigest()[:8]}
        ident(f"W5 NEG {neg} rows carry neg and the kept hash per circuit", all(U[(neg, k, b)][1][0] == str(neg) and U[(neg, k, b)][1][2] == kh[k] for k in (0, 1) for b in range(3)))
    ident("W5 NEG changes C4 (>= 1e-6)", max(abs(U[(1, k, b)][0] - U[(0, k, b)][0]) for k in (0, 1) for b in range(3)) >= 1e-6)
    o1 = os.path.join(work, "w5w_1"); c, t = sh(dict(E, NEG=0, OUT=o1), twd, n, W)
    ident("W5 resume with other settings refused (exit 3)", c == 3 and "@@HEADER_MISMATCH@@" in t)
    c, t = sh(dict(E, NEG=1, OUT=o1), twd, n, W); nrow = sum(1 for l in open(os.path.join(o1, "values_U.tsv")) if not l.startswith("#"))
    ident("W5 resume with the same settings skips every value", c == 0 and nrow == 6 and "value 0 1000 0: work" not in t)
    ok_ = os.path.join(work, "w5w_kill"); c1, t1 = sh(dict(E, NEG=0, OUT=ok_, CLIST="0", HG_DIE_AT="s3r0", HG_DIE_RANK=0), twd, n, W)
    c2, t2 = sh(dict(E, NEG=0, OUT=ok_, CLIST="0", HG_RUN=f"wl{os.getpid()}b"), twd, n, W)
    rk = {int(l.split("\t")[4]): float(l.split("\t")[7]) for l in open(os.path.join(ok_, "values_U.tsv")) if not l.startswith("#")}
    ident("W5 killed in stage 3, then resumed from the stage markers", c1 != 0 and "@@DIE@@ s3r0" in t1 and c2 == 0 and "stage 2 found complete" in t2 and "stage 3 replica 0 found complete" in t2 and sorted(rk) == [0, 1, 2])
    diff("W5 resumed value vs uninterrupted", [rk[b] for b in range(3)], [U[(0, 0, b)][0] for b in range(3)])
    c, t = sh(dict(E, NEG=0, OUT=os.path.join(work, "w5w_x"), CLIST="0 1 2"), twd, n, W)
    ident("W5 KEPTFILE without a line for a circuit of the run refused (exit 3)", c == 3 and "no kept set for circuits [2]" in t)
    c, t = sh(dict(E, NEG=0, OUT=os.path.join(work, "w5w_y"), KEPT=",".join(map(str, KA))), twd, n, W)
    ident("W5 KEPT with KEPTFILE refused (exit 3)", c == 3 and "KEPT and KEPTFILE together" in t)
    c, t = sh(dict(E, NEG=0, OUT=os.path.join(work, "w5w_z"), ESEED_MODE="v3"), twd, n, W)
    ident("W5 unknown ESEED_MODE refused (exit 3) before any file is written", c == 3 and "@@BAD_SETTING@@ ESEED_MODE" in t and not os.path.exists(os.path.join(work, "w5w_z", "values_U.tsv")))
    Ec = dict(E, F=0.2, NEG=0, CLIST="0"); Uc = {}
    for lab, die in (("a", None), ("b", "s3r0"), ("c", "Xpart")):
        o = os.path.join(work, f"w5c_{lab}"); ex = dict(HG_DIE_AT=die, HG_DIE_RANK=0) if die else {}
        c1, t1 = sh(dict(Ec, OUT=o, **ex), twd, n, W); c2, t2 = (sh(dict(Ec, OUT=o, HG_RUN=f"wl{os.getpid()}{lab}"), twd, n, W) if die else (0, ""))
        Uc[lab] = {int(l.split("\t")[4]): float(l.split("\t")[7]) for l in open(os.path.join(o, "values_U.tsv")) if not l.startswith("#")}
        if die: ident(f"W5 F 0.2 killed at {die}, resumed (exit 0, 3 values)", c1 != 0 and f"@@DIE@@ {die}" in t1 and c2 == 0 and "found complete" in t2 and sorted(Uc[lab]) == [0, 1, 2])
        else: ident("W5 F 0.2 uninterrupted run computed 3 values", c1 == 0 and "value 0 1000 0: work" in t1 and sorted(Uc[lab]) == [0, 1, 2])
    for lab in "bc": diff(f"W5 F 0.2 resumed value ({lab}) vs uninterrupted", [Uc[lab][b] for b in range(3)], [Uc["a"][b] for b in range(3)])
    ident("W5 F 0.2 compressed values differ from the exact chain (>= 1e-6)", max(abs(Uc["a"][b] - U[(0, 0, b)][0]) for b in range(3)) >= 1e-6)
    fa = os.path.join(work, "w5c_a", "values_U.tsv"); h0 = open(fa).read().splitlines()[0]; open(fa, "w").write(h0 + "\n")
    c, t = sh(dict(Ec, OUT=os.path.join(work, "w5c_a")), twd, n, W)
    ident("W5 finished and cleaned work directory with its row deleted refused (exit 3)", c == 3 and "@@STALE_WORKDIR@@" in t)
    op = os.path.join(work, "w5w_p"); os.makedirs(op); L0 = open(os.path.join(work, "w5w_0", "values_U.tsv")).read().splitlines()
    open(os.path.join(op, "values_U.tsv"), "w").write(L0[0] + "\n" + L0[1][:40])
    c, t = sh(dict(E, NEG=0, OUT=op), twd, n, W)
    ident("W5 cut-off row refused (exit 3)", c == 3 and "@@PARTIAL_ROW@@" in t)
print("@@GATE_DONE@@", flush=True)
