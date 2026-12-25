#!/usr/bin/env python3
"""The waist engine on rule-D truncated circuits, one GPU process: gates of the engine, and a small driver for values that fit one GPU. The
production driver for several GPUs is tw_dist_k.py.
The truncated circuit is handed to the engine as an ordinary circuit dict in the worldline frame (trunc/wlc21.wl_circuit):
qubit i = kept worldline K[i], two-qubit gates diagonal, cut gates = diagonal single-qubit gates carrying the frozen field.
One value = one circuit k, one sign sample (seed), one branch (no insertion, or a Pauli pair of trunc21.pauli_pairs):
  est  = engine estimate of C4: mean over the R/2 replica pairs of Re <w3_A|M|w3_B> (m = F x 2^W kept amplitudes per compression;
         F = 0 means no compression, the exact chain)
  dir  = the same C4 by the direct worldline state vector (wl21.c4_wl), when DIRECT=1
modes:  gate n k W      TW1 c4_exact(worldline-frame circuit) vs c4_wl, engine exact chain vs c4_wl; TW2 engine with compression
                        (8 replicas, all pairs) against the exact value in units of its own standard error
        dgate n k W     TW3 the distributed engine (hgt_dist, one rank) without compression vs c4_wl; TW4 (DG_F set) with compression, 8 replicas
        bgate           BG hgt.BigBlock (chunked routines) against the original routines on a random vector
        run  n W k0 k1  one JSON line per value: circuit, seed, branch, est, pair estimates, dir, kept counts, seconds; a rerun skips values
                        already in OUT/vals.jsonl (it does not check that they were made with the same settings)
env: HGD (required: the directory of the engine files, rc/waist), GZIP or GCACHE, GPU, ENGINE hg | hgt (flat or generalized cut), TCUT (cut moment,
     even; required for hgt and dgate), W1S (host slices of stage 2), DT c64 | c128, NP (Pauli pairs, default 2), OUT, SIGNS (default 1),
     SEED0 (1000), F (kept fraction, default 0.1), R (replicas, default 2), DIRECT (default 0), ESEED (engine seed base, default 700000),
     SHOWCUT (print the block sizes); gates: SEED (default 5); dgate: WORKROOT (required), TOL, DG_F, and W1F16, PHASE16, FUSE, W1SLICES (hg_dist3.py)"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.environ["HGD"])
from google_circ import load, c4_exact
from trunc21 import pauli_pairs
from wl21 import Trunc, c4_wl
from wlc21 import wl_circuit, wl_pauli

def engine_c4(Cw, P1, P2, F, R, seed, xp, dt, allpairs=False):
    """ENGINE=hg: hg_gpu, flat cut at the insertion moment. ENGINE=hgt: generalized cut planned at the even moment TCUT
    (hgt.plan: staircase cut, labels). W1S = number of stage-2 slices held on the host one at a time."""
    m = None if F <= 0 else F * 2.0 ** Cw["n"]; S = int(os.environ.get("W1S", 1))
    if os.environ.get("ENGINE", "hg") == "hgt":
        import hgt_gpu
        from hgt import plan, Cut
        hgt_gpu.TAU = plan(Cw, int(os.environ["TCUT"]))
        if os.environ.get("SHOWCUT"): print(f"   cut at {os.environ['TCUT']}: {Cut(Cw, hgt_gpu.TAU).sizes()}", flush=True)
        return hgt_gpu.run(Cw, P1, P2, m, R if m is not None else 1, S, seed, xp, dt, allpairs)
    from hg_gpu import run
    return run(Cw, P1, P2, m, R if m is not None else 1, S, seed, xp, dt, allpairs)

if __name__ == "__main__":
    mode = sys.argv[1]; out = os.environ.get("OUT", "."); NP = int(os.environ.get("NP", 2)); t0 = time.time()
    import cupy as cp
    cp.cuda.Device(int(os.environ.get("GPU", "0"))).use(); F = float(os.environ.get("F", 0.1)); R = int(os.environ.get("R", 2))
    from trunc21 import GPUSim
    if mode == "gate":
        n, k, W = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); C = load(n, k); T = Trunc(C, W, int(os.environ.get("SEED", 5))); Cw = wl_circuit(T)
        sim = GPUSim(os.environ.get("GPU", "0"), "c128"); pp = [(None, None)] + pauli_pairs(n, k, 2); bad = 0
        for b, (P1, P2) in enumerate(pp):
            d = c4_wl(sim, T, P1, P2); Pw = (wl_pauli(T, P1), wl_pauli(T, P2)); ex = c4_exact(Cw, *Pw)
            e0, _ = engine_c4(Cw, *Pw, 0.0, 1, 1, cp, np.complex128)
            print(f"TW1 {n}q k {k} W {W} br {b}: direct {d:+.12f}  dense worldline-frame circuit {ex:+.12f} |diff| {abs(ex - d):.2e}  engine exact chain {e0[0]:+.12f} |diff| {abs(e0[0] - d):.2e}", flush=True)
            bad += abs(ex - d) > 1e-10 or abs(e0[0] - d) > 1e-10
            est, info = engine_c4(Cw, *Pw, F, 8, 4242 + b, cp, np.complex128, True); X = info["X"]; iu = np.triu_indices(8, 1)
            pairs = (X[iu] + X.T[iu]) / 2; mean = pairs.mean(); se = np.std([est_ for est_ in est], ddof=1) / np.sqrt(len(est))
            print(f"TW2 {n}q k {k} W {W} br {b}: F {F} R 8: mean over all pairs {mean:+.8f}  exact {d:+.8f}  diff {mean - d:+.2e}  = {(mean - d) / se:+.2f} standard errors of the 4 disjoint pairs ({se:.1e}); kept {info['n2'][0]}, {info['n3'][0]} of {2 ** Cw['n']}", flush=True)
            bad += abs((mean - d) / se) > 5
        print(f"@@GATE_{'FAILED' if bad else 'DONE'}@@ {time.time() - t0:.0f} s", flush=True); sys.exit(1 if bad else 0)
    if mode == "bgate":
        # hgt.BigBlock (chunked norm, float16 conversion, threshold, draw) against the original routines, on a random heavy-tailed vector
        import hgt_dist as hd
        from hgt import plan, BigBlock, TWO_PI_16
        C = load(23, 0); T = Trunc(C, 18, 5); Cw = wl_circuit(T); hd.TAU = plan(Cw, 18); E = hd.MAKE(Cw, cp, np.complex64, None, None); bad = 0
        g = np.random.default_rng(7); n = 1 << 20; xh = ((g.normal(size=n) + 1j * g.normal(size=n)) * np.exp(2 * g.normal(size=n))).astype(np.complex64); xh[g.random(n) < 0.3] = 0
        x = cp.asarray(xh); BigBlock.CH = 4096; assert E._big(x)
        r = abs(E.norm2(x) / float(np.sum(xh.real.astype(np.float64) ** 2 + xh.imag.astype(np.float64) ** 2)) - 1); bad += r > 1e-12; print(f"BG norm2: relative difference {r:.1e}", flush=True)
        w = cp.asarray((g.normal(size=(n, 2)) * 300).astype(np.float16)); sc = 1234.5
        ref = ((w[..., 0].astype(cp.float32) + 1j * w[..., 1].astype(cp.float32)) / sc).astype(np.complex64).reshape(-1); d = float(cp.abs(E.f16c(w, sc) - ref).max()); bad += d != 0
        print(f"BG f16c: max difference from the original expression {d:.1e}", flush=True)
        for tg in (1e3, 1e4, 1e5):
            t1 = E.tau_for(x, tg); t0_ = hd.Engine3.tau_for(E, x, tg); r = abs(t1 / t0_ - 1); bad += r > 1e-6; print(f"BG tau target {tg:.0e}: chunked {t1:.8e} original {t0_:.8e} relative difference {r:.1e}", flush=True)
        tau = E.tau_for(x, 1e4); a = np.abs(xh); p = np.minimum(1.0, a / tau); exp_lo = p[a < tau].sum(); sd_lo = np.sqrt((p * (1 - p))[a < tau].sum())
        for ph in ("1", "0"):
            os.environ["PHASE16"] = ph; ih, vh, il, pl = E.draw(x, tau, [3, 1, 4]); ok = True
            if ph == "1":
                ok &= np.array_equal(ih, np.flatnonzero(a >= tau).astype(np.uint32)) and np.array_equal(vh, xh[ih]); nlo = il.size
                dphi = np.angle(np.exp(1j * (pl.astype(np.float64) * TWO_PI_16 - np.angle(xh[il])))); ok &= bool(np.all(np.diff(il.astype(np.int64)) > 0)) and float(np.abs(dphi).max()) <= TWO_PI_16 * 0.51 + 1e-6
            else:
                hi = a[ih] >= tau; ok &= np.array_equal(ih[hi], np.flatnonzero(a >= tau).astype(np.uint32)) and np.array_equal(vh[hi], xh[ih[hi]]); nlo = int((~hi).sum())
                ok &= bool(np.all(np.diff(ih.astype(np.int64)) > 0)) and bool(np.allclose(np.abs(vh[~hi]), tau, rtol=1e-5)) and float(np.abs(np.angle(vh[~hi] / xh[ih[~hi]])).max()) < 1e-5
            z = (nlo - exp_lo) / sd_lo; ok &= abs(z) < 6; bad += not ok
            print(f"BG draw PHASE16={ph}: kept above tau {int((a >= tau).sum())}, sampled below tau {nlo} (expected {exp_lo:.0f}, {z:+.2f} sd), all checks {'ok' if ok else 'FAILED'}", flush=True)
        print(f"@@GATE_{'FAILED' if bad else 'DONE'}@@ {time.time() - t0:.0f} s", flush=True); sys.exit(1 if bad else 0)
    if mode == "dgate":
        # the distributed engine (hgt_dist, one rank) without compression: both replicas are the exact w3, so X[0, 1] = C4
        n, k, W = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); C = load(n, k); T = Trunc(C, W, int(os.environ.get("SEED", 5))); Cw = wl_circuit(T)
        import hgt_dist as hd, shutil
        from hgt import plan
        dtn = os.environ.get("DT", "c128"); dt = np.complex128 if dtn == "c128" else np.complex64; sim = GPUSim(os.environ.get("GPU", "0"), dtn)
        hd.TAU = plan(Cw, int(os.environ["TCUT"])); bad = 0; tol = float(os.environ.get("TOL", 1e-10))
        for b, (P1, P2) in enumerate([(None, None)] + pauli_pairs(n, k, 1)):
            work = os.path.join(os.environ["WORKROOT"], f"dgate_{n}_{W}_{b}_{os.getpid()}"); d = c4_wl(sim, T, P1, P2)
            X, info = hd.run(Cw, wl_pauli(T, P1), wl_pauli(T, P2), None, 2, 77 + b, cp, dt, work); shutil.rmtree(work, ignore_errors=True)
            bad += abs(X[0, 1] - d) > tol
            if os.environ.get("DG_F"):                                # compressed, 8 replicas: all-pairs mean against the exact value
                Rg = 8; X8, _ = hd.run(Cw, wl_pauli(T, P1), wl_pauli(T, P2), float(os.environ["DG_F"]) * 2.0 ** W, Rg, 555 + b, cp, dt, work + "c"); shutil.rmtree(work + "c", ignore_errors=True)
                off = ~np.eye(Rg, dtype=bool); U = X8[off].mean(); Uj = np.array([X8[np.ix_(q, q)][~np.eye(Rg - 1, dtype=bool)].mean() for q in [[i for i in range(Rg) if i != r] for r in range(Rg)]])
                se = np.sqrt((Rg - 1) / Rg * np.sum((Uj - Uj.mean()) ** 2)); bad += abs(U - d) > 5 * se
                print(f"TW4 {n}q k {k} W {W} br {b}: compressed F {os.environ['DG_F']} R 8: U {U:+.8f}  exact {d:+.8f}  = {(U - d) / se:+.2f} jackknife standard errors ({se:.1e})", flush=True)
            print(f"TW3 {n}q k {k} W {W} br {b} {dtn} (W1F16 {os.environ.get('W1F16', '0')}, PHASE16 {os.environ.get('PHASE16', '0')}, FUSE {os.environ.get('FUSE', '0')}, slices {os.environ.get('W1SLICES', '1')}): "
                  f"distributed engine {X[0, 1]:+.12f}  direct {d:+.12f}  |diff| {abs(X[0, 1] - d):.2e}", flush=True)
        print(f"@@GATE_{'FAILED' if bad else 'DONE'}@@ {time.time() - t0:.0f} s", flush=True); sys.exit(1 if bad else 0)
    n, W, k0, k1 = (int(x) for x in sys.argv[2:6]); S = int(os.environ.get("SIGNS", 1)); S0 = int(os.environ.get("SEED0", 1000))
    dt = np.complex64 if os.environ.get("DT", "c64") == "c64" else np.complex128; direct = os.environ.get("DIRECT", "0") == "1"
    sim = GPUSim(os.environ.get("GPU", "0"), os.environ.get("DT", "c64")) if direct else None; es = int(os.environ.get("ESEED", 700000))
    done = set()
    if os.path.exists(os.path.join(out, "vals.jsonl")):
        for l in open(os.path.join(out, "vals.jsonl")):
            r = json.loads(l); done.add((r["k"], r["seed"], r["br"]))
    for k in range(k0, k1):
        C = load(n, k); pp = [(None, None)] + pauli_pairs(n, k, NP)
        for seed in range(S0, S0 + S):
            T = Trunc(C, W, seed); Cw = wl_circuit(T)
            for b, (P1, P2) in enumerate(pp):
                if (k, seed, b) in done: continue
                t1 = time.time(); Pw = (wl_pauli(T, P1), wl_pauli(T, P2))
                est, info = engine_c4(Cw, *Pw, F, R, es + 100000 * k + 1000 * (seed - S0) + 10 * b, cp, dt); t2 = time.time()
                d = None
                if direct: sim.cache.clear(); d = c4_wl(sim, T, P1, P2)
                rec = dict(n=n, W=W, k=k, seed=seed, br=b, F=F, R=R, cut=T.cut, est=float(np.mean(est)), pairs=[float(x) for x in est], dir=d,
                           n2=info["n2"], n3=info["n3"], t=info["t"], sec=round(t2 - t1, 1), sec_dir=round(time.time() - t2, 1))
                with open(os.path.join(out, "vals.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
                print(f"{n}q W {W} k {k} seed {seed} br {b}: PathTube {rec['est']:+.6f}" + (f"  direct {d:+.6f}  diff {rec['est'] - d:+.1e}" if direct else "") + f"  {rec['sec']} s", flush=True)
    print(f"@@DONE@@ {n} {W} {k0} {k1} {time.time() - t0:.0f} s", flush=True)
