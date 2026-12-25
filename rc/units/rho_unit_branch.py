#!/usr/bin/env python3
"""Branch-parallel driver of the dense-state GPU engine (rho_unit_gpu.run_unit), for several GPUs and nodes: one task = one (circuit k, branch b),
b = 0 the uninserted branch, b = 1..NSAMP the Pauli-inserted ones (strings from default_rng(4242 + k)). Worker w of W takes the tasks
whose global index is = w mod W; every task evaluates all (unit, m) combinations and appends one line per value to its own file OUT/w<w>.tsv
(circuit, branch, unit, m, C4, discarded weight of that branch), flushed at once, so a killed job keeps what it finished and a rerun
skips finished values. Every new worker file starts with a stamp line (nq, NSAMP, DTYPE, CHUNK_AXES, FAST_FRAME, GPU_EIGH, engine md5);
a rerun into a file with a different stamp stops, and merge refuses files with different stamps. The engine md5 is that of the source
files, so an edited source, comments included, does not continue an old file. Files without a stamp are read as they are.
Merge: C4 = branch 0, off = branch 0 - mean(branches 1..NSAMP), per (unit, m), against Google's published values; exit 1 when values are
missing (ALLOW_MISSING=1 merges a partial run).
usage: python rho_unit_branch.py run nq     env: GZIP, UNITS (3x3; ";"-separated), PT_M, NCIRC (50), NSAMP (20), GPUS (local ids), WORKER0 (global id of
                                               the first local GPU), NWORKERS (total), OUT (directory), and the engine's DTYPE, CHUNK_AXES, FAST_FRAME, GPU_EIGH
       python rho_unit_branch.py merge nq   env: GZIP, OUT, NCIRC, NSAMP, TSV (output table)"""
import os, sys, glob, time, hashlib, numpy as np
from multiprocessing import Process
from google_circ import load, published_offdiag
from rho_unit import units_of

NSAMP = int(os.environ.get("NSAMP", "20")); NC = int(os.environ.get("NCIRC", "50")); OUT = os.environ.get("OUT", "branch_out")
HERE = os.path.dirname(os.path.abspath(__file__))
def tasks(): return [(k, b) for k in range(NC) for b in range(NSAMP + 1)]
def stamp(nq):
    md5 = hashlib.md5(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("rho_unit_gpu.py", "rho_unit.py", "rho_google.py", "google_circ.py"))).hexdigest()
    return f"# rho_unit_branch nq={nq} NSAMP={NSAMP} DTYPE={os.environ.get('DTYPE', 'c128')} CHUNK_AXES={os.environ.get('CHUNK_AXES', '0')} FAST_FRAME={os.environ.get('FAST_FRAME', '0')} GPU_EIGH={os.environ.get('GPU_EIGH', '0')} engine_md5={md5}"
def run_worker(gpu, wid, nw, nq, units, ms):
    from rho_unit_gpu import run_unit, backend, LAST_DISCARD, EIGH_FALLBACK
    xp = backend(gpu)
    fn = os.path.join(OUT, f"w{wid:03d}.tsv"); done = set(); st = stamp(nq)
    if os.path.exists(fn):
        for l in open(fn):
            if l.startswith("#"):
                if l.rstrip("\n") != st: raise RuntimeError(f"{fn} was written by another setting: {l.strip()} (now {st})")
                continue
            r = l.split("\t"); done.add((int(r[0]), int(r[1]), r[2], int(r[3])))
    new = not os.path.exists(fn) or os.path.getsize(fn) == 0; f = open(fn, "a"); cache = {}
    if new: f.write(st + "\n"); f.flush()
    for i, (k, b) in enumerate(tasks()):
        if i % nw != wid: continue
        todo = [(sh, m) for sh in units for m in ms if (k, b, sh, m) not in done]
        if not todo: continue
        if k not in cache:
            C = load(nq, k); rng = np.random.default_rng(4242 + k)
            cache = {k: (C, [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(NSAMP)])}
        C, strings = cache[k]; t0 = time.time()
        for sh, m in todo:
            try: v = run_unit(xp, C, [strings[b]], m, sh)[0]
            except FloatingPointError as e: print(f"  w{wid} circuit {k} branch {b} {sh} m {m}: FAILED ({e}), no row written", flush=True); continue
            f.write(f"{k}\t{b}\t{sh}\t{m}\t{v:.15e}\t{LAST_DISCARD[0]:.15e}\n"); f.flush()
        print(f"  w{wid} circuit {k} branch {b}: {time.time() - t0:.0f} s, host eigh fallbacks so far {EIGH_FALLBACK[0]}", flush=True)
if __name__ == "__main__":
    mode, nq = sys.argv[1], int(sys.argv[2])
    if mode == "run":
        os.makedirs(OUT, exist_ok=True); gpus = [int(x) for x in os.environ.get("GPUS", "0").split(",")]
        w0, nw = int(os.environ.get("WORKER0", "0")), int(os.environ.get("NWORKERS", str(len(gpus))))
        if w0 > 0 and "NWORKERS" not in os.environ: sys.exit("WORKER0 > 0 needs NWORKERS (the total over all nodes)")
        if w0 + len(gpus) > nw: sys.exit(f"workers {w0}..{w0 + len(gpus) - 1} do not fit NWORKERS = {nw}: some would get no tasks")
        units = os.environ.get("UNITS", "3x3").split(";"); ms = [int(float(x)) for x in os.environ["PT_M"].split(",")]
        print(f"# rho_unit_branch {nq}q NC {NC} NSAMP {NSAMP} UNITS {units} PT_M {ms} workers {w0}..{w0 + len(gpus) - 1} of {nw}", flush=True)
        ps = [Process(target=run_worker, args=(g, w0 + i, nw, nq, units, ms)) for i, g in enumerate(gpus)]
        for p in ps: p.start()
        for p in ps: p.join()
        bad = [p.exitcode for p in ps if p.exitcode != 0]
        if bad: print("@@FAILED@@ exit codes", bad, flush=True); sys.exit(1)
        print("@@DONE@@", flush=True)
    else:
        from rho_table import pear, snr
        vals = {}; stamps = set()
        for fn in sorted(glob.glob(os.path.join(OUT, "w*.tsv"))):
            for l in open(fn):
                if l.startswith("#"): stamps.add(l.strip()); continue
                k, b, sh, m, v = l.rstrip("\n").split("\t")[:5]; vals[(int(k), int(b), sh, int(m))] = float(v)
        if len(stamps) > 1: sys.exit("worker files from different settings:\n" + "\n".join(sorted(stamps)))
        print(f"# stamp: {stamps.pop() if stamps else 'none (files from before pathtube-dev2.0)'}")
        combos = sorted({(sh, m) for (_, _, sh, m) in vals}); pub = published_offdiag(nq)[:NC]; C0 = load(nq, 0)
        missing = [(k, b, sh, m) for k in range(NC) for b in range(NSAMP + 1) for sh, m in combos if (k, b, sh, m) not in vals]
        print(f"# merge {nq}q: {len(vals)} values, missing {len(missing)}")
        if missing and os.environ.get("ALLOW_MISSING") != "1": print("@@FAILED@@ missing values, e.g.", missing[:3]); sys.exit(1)
        rows = {}
        for sh, m in combos:
            ks = [k for k in range(NC) if all((k, b, sh, m) in vals for b in range(NSAMP + 1))]
            for k in ks:
                c = [vals[(k, b, sh, m)] for b in range(NSAMP + 1)]; rows.setdefault(k, {})[f"C4_u{sh}_{m}"] = c[0]; rows[k][f"off_u{sh}_{m}"] = c[0] - float(np.mean(c[1:]))
            if len(ks) >= 3:
                Y = np.array([rows[k][f"off_u{sh}_{m}"] for k in ks]); E = pub[ks]; r = pear(E, Y); fr = sum(4 ** len(g) for g in units_of(C0, sh)); n = C0["n"]
                print(f"    u{sh}_{m}: circuits {len(ks)}  params {(m + fr) / (1 << n):6.2%}  rho {r:+.3f}  SNR {snr(r):.2f}  (against published)")
        if os.environ.get("TSV"):
            keys = sorted({x for r in rows.values() for x in r})
            with open(os.environ["TSV"], "w") as f:
                f.write("circuit\tpublished\toff_exact\t" + "\t".join(keys) + "\n")
                for k in sorted(rows): f.write(f"{k}\t{pub[k]:.12e}\t{pub[k]:.12e}\t" + "\t".join(f"{rows[k].get(x, float('nan')):.12e}" for x in keys) + "\n")
