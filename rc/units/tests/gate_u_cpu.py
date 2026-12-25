#!/usr/bin/env python3
"""Gates U1-U6 of the dense qubit-unit engines, CPU (numpy, 18-qubit circuits of fig4c). usage: gate_u_cpu.py (env GZIP)
U1 m = 2^n: every unit shape reproduces the dense exact C4 (independent path: rho_google.run_pt, no frames).
U2 1x1 units = pt_layer_pfno (rho_google.run_pf, the single-qubit co-moving frame) at m = 4 %.
U3 rho_unit_gpu.run_unit with the numpy backend = rho_unit.run_unit (CPU) at two (unit, m) points away from cut near-ties.
U3c CHUNK_AXES = 1, 2, 3 (the memory-lean path) = CHUNK_AXES = 0, numpy backend, 3x3 at m = 2^n - 1 (every
    rotation runs, the cut removes almost nothing) to 1e-12. Not gated, printed: the same comparison at m = 131072 (50 %), where the
    changed summation order flips near-ties at the cut; that difference (~1e-3 per branch at 18 qubits) is the rounding-order floor of
    the method, not a property of the code.
U4 rho_unit_gpu's cut (exponent histogram + in-bin partition) = np.partition top-m, bitwise, 300 random vectors (ties, zeros, 1e-25).
   The gate executes the source text of cut() taken from rho_unit_gpu.py.
U5 rho_unit_branch (task = circuit x branch) = rho_unit_gpu.run_unit per circuit, 2 circuits x 2 branches; a rerun adds no line (restart
   skips finished tasks); a rerun with another DTYPE stops (stamp); merge exits 0 on the complete set and 1 with one value removed.
U6 fixed numbers: C4 and off-diag of circuits 0-1 for 2x2+0,1 at m = 10486 and 131072 = the stored values (ref_u_18q_plaq.tsv) to 1e-12."""
import os, sys, glob, tempfile, subprocess, numpy as np
from gu_common import check, strings_of, ref_rows, done, load, amax, HERE
import rho_unit as R, rho_unit_gpu as G
from rho_google import run_pt, run_pf
np.random.seed(0)
C = load(18, 0); st = strings_of(C, 0, 1); N = 1 << 18; ex = run_pt(C, st, N, "block")
check("U1 full m = exact (1x1, 1x2, 2x2, 2x3, 3x3, 2x2+1,1)", amax(abs(a - b) for sh in ("1x1", "1x2", "2x2", "2x3", "3x3", "2x2+1,1") for a, b in zip(R.run_unit(C, st, N, sh), ex)), 1e-12)
check("U2 1x1 units = pt_layer_pfno at m = 10486", amax(abs(a - b) for a, b in zip(R.run_unit(C, st, 10486, "1x1"), run_pf(C, st, 10486, True))), 1e-12)
check("U3 numpy backend of rho_unit_gpu = rho_unit (2x2+0,1 m=10486; 3x3 m=131072)",
      amax(abs(a - b) for sh, m in (("2x2+0,1", 10486), ("3x3", 131072)) for a, b in zip(G.run_unit(np, C, st, m, sh), R.run_unit(C, st, m, sh))), 1e-12)
def chunked(m, ch):
    os.environ["CHUNK_AXES"] = ch; v = G.run_unit(np, C, st, m, "3x3"); os.environ["CHUNK_AXES"] = "0"; return v
base = G.run_unit(np, C, st, N - 1, "3x3")
check("U3c CHUNK_AXES=1,2,3 = CHUNK_AXES=0 (numpy, 3x3 m=2^n-1)", amax(abs(a - b) for ch in "123" for a, b in zip(chunked(N - 1, ch), base)), 1e-12)
fl = amax(abs(a - b) for a, b in zip(chunked(131072, "2"), G.run_unit(np, C, st, 131072, "3x3")))
print(f"     U3c floor (not gated): CHUNK_AXES=2 vs 0 at 3x3 m=131072, max per-branch difference {fl:.3e}", flush=True)
src = open(os.path.join(HERE, "..", "rho_unit_gpu.py")).read(); body = src[src.index("    BLK = 1 << 26"):src.index("    def app_full(T, G, axes):")]
ns = {"xp": np, "np": np, "DISC": [0.0]}; exec("def make(BLK_):\n" + body.replace("    BLK = 1 << 26", "    BLK = BLK_") + "    return cut\n", ns)
rng = np.random.default_rng(0); bad = 0
for t in range(300):
    n = int(rng.integers(50, 5000)); m = int(rng.integers(1, n)); blk = int(rng.choice([7, 64, 1 << 26]))
    v = (rng.normal(size=n) + 1j * rng.normal(size=n)) * np.exp(rng.normal(0, 8, n))
    if t % 4 == 1: v[rng.random(n) < 0.5] = 0
    if t % 4 == 2: v = np.round(v, 1)
    if t % 4 == 3: v = v * 1e-25
    ref = v.copy(); a2 = np.abs(ref) ** 2
    if m < np.count_nonzero(a2): ref[a2 < np.partition(a2, n - m)[n - m]] = 0
    w = v.copy(); ns["make"](blk)(w, m); bad += not np.array_equal(w, ref)
check("U4 cut = np.partition top-m, mismatching vectors of 300", bad, 0)
with tempfile.TemporaryDirectory() as d:
    os.environ.update(OUT=d, NCIRC="2", NSAMP="1", ALLOW_CPU="1"); sys.modules["cupy"] = None   # in-process, numpy backend (import cupy fails)
    import importlib, rho_unit_branch as B; importlib.reload(B)
    B.run_worker(0, 0, 1, 18, ["3x3"], [39321])
    vals = {}; fn = os.path.join(d, "w000.tsv"); n1 = len(open(fn).readlines())
    for l in open(fn):
        if not l.startswith("#"): k, b, sh, m, x = l.split("\t")[:5]; vals[(int(k), int(b))] = float(x)
    B.run_worker(0, 0, 1, 18, ["3x3"], [39321]); n2 = len(open(fn).readlines())
    os.environ["DTYPE"] = "c64"
    try: B.run_worker(0, 0, 1, 18, ["3x3"], [39321]); stopped = False
    except RuntimeError: stopped = True
    os.environ["DTYPE"] = "c128"
    env = dict(os.environ, OUT=d, NCIRC="2", NSAMP="1"); mg = lambda: subprocess.run([sys.executable, os.path.join(HERE, "..", "rho_unit_branch.py"), "merge", "18"],
                                                                                     env=env, capture_output=True, text=True).returncode
    e_full = mg(); lines = open(fn).readlines(); open(fn, "w").writelines(lines[:-1]); e_miss = mg()
    print(f"     U5 restart: lines {n1} -> {n2}; stamp mismatch stops: {stopped}; merge exit complete {e_full}, one value removed {e_miss}", flush=True)
    dif = 0.0
    for k in (0, 1):
        Ck = load(18, k); ref = G.run_unit(np, Ck, strings_of(Ck, k, 1), 39321, "3x3"); dif = amax(dif, amax(abs(ref[b] - vals[(k, b)]) for b in (0, 1)))
check("U5 branch driver = per-circuit run_unit (2 circuits x 2 branches)", dif, 1e-15)
check("U5b restart adds no line, stamp mismatch stops, merge exit codes (failed sub-checks)", int(n2 != n1) + int(not stopped) + int(e_full != 0) + int(e_miss != 1), 0)
REF = ref_rows(); dif = 0.0
for k in (0, 1):
    Ck = load(18, k); s20 = strings_of(Ck, k, 20)
    for m in (10486, 131072):
        v = R.run_unit(Ck, s20, m, "2x2+0,1"); c4, off = v[0], v[0] - float(np.mean(v[1:]))
        dif = amax(dif, abs(c4 - float(REF[k][f"C4_uplaq_{m}"])), abs(off - float(REF[k][f"off_uplaq_{m}"])))
check("U6 fixed numbers: 18q circuits 0-1, 2x2+0,1, m = 10486 / 131072, C4 and off-diag vs production", dif, 1e-12)
done()
