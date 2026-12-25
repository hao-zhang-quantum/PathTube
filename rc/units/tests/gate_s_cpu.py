#!/usr/bin/env python3
"""Gates S1-S6, S8, S9 of the sparse engine, CPU, 18 qubits. The dense engine rho_unit_gpu.run_unit is the independent reference: it is a different
state representation and shares only the circuit reader and the gate matrices, which U1-U7 tie to Google's published values.
S1 m = 2^n against dense; S2 truncated against dense, within the method's floor; S3 Sink against a cut of all candidates; S4 three ranks
against one; S5 mutants: a shard on the pair's own units splits groups, the norm guard must fire, and a raised start threshold must be
counted; S6 the shard hash in every key position; S8 the estimators of extrap_w.py on data with a known answer; S9 plans (unit_plan.py): every shape is a rewrite of
the same circuit, so at m = 2^n it equals the dense engine on another partition, and two mutants of the relabelling must miss that. Values are printed in full, so two runs can be compared digit by digit."""
import os
for v in ("OMP", "OPENBLAS", "MKL", "VECLIB"): os.environ[f"{v}_MAXIMUM_THREADS" if v == "VECLIB" else f"{v}_NUM_THREADS"] = "1"   # before numpy: S4 and S5 fork their ranks, and a forked child hangs in a BLAS whose threads the parent has started
import sys, tempfile, numpy as np
import multiprocessing
mp = multiprocessing.get_context("fork")
from gu_common import check, amax, strings_of, done, load
os.environ.setdefault("DTYPE", "c128"); os.environ["ALLOW_CPU"] = "1"; os.environ.setdefault("FAST_FRAME", "1")
import rho_unit_gpu as D, rho_unit_sparse as E, sparse_comm
nq, sh = 18, "3x3"; C = load(nq, 0); strs = strings_of(C, 0, 2); N = 1 << C["n"]
def sparse(m, st): return E.run_unit(np, C, st, m, sh), list(E.LAST_DISCARD)
def dense(m, st): return D.run_unit(np, C, st, m, sh), list(D.LAST_DISCARD)
def show(tag, v, w): print(f"  {tag}: C4 {[f'{x:.15e}' for x in v]} w {[f'{x:.15e}' for x in w]}", flush=True)
# S1
d, _ = dense(N, strs); v, w = sparse(N, strs); show("S1 sparse m = 2^n", v, w); check("S1 sparse = dense at m = 2^n, three branches", amax(abs(np.array(v) - np.array(d))), 1e-11)
# S2
for f, tc, tw in ((0.3, 2e-3, 0.02), (0.1, 3e-3, 0.02)):
    m = int(f * N); dv, dw = dense(m, strs); v, w = sparse(m, strs); show(f"S2 sparse f = {f}", v, w)
    check(f"S2 f = {f}: C4 within the floor of dense", amax(abs(np.array(v) - np.array(dv))), tc); check(f"S2 f = {f}: discarded weight within dense + floor", amax(abs(np.array(w) - np.array(dw))), tw)
# S3
rng = np.random.default_rng(0); U = [[0, 1, 2], [3, 4, 5]]; S = E.State(np, U, np.complex128); n = 512; m = 700; S.key = S.key[:0]; S.amp = S.amp[:0]; S.lthr = 0.0
rk = (np.arange(n, dtype=np.int64)) << 6; X = rng.normal(size=(n, 8, 8)) + 1j * rng.normal(size=(n, 8, 8)); X /= np.linalg.norm(X); out = E.Sink(S, m, 32 * 64, n * 64, np.complex128)
for a in range(0, n, 32): out.add(rk[a:a + 32], X[a:a + 32], (0, 3))
out.done(); a2 = np.abs(X.ravel()) ** 2; t = np.partition(a2, a2.size - m)[a2.size - m]; idx = np.nonzero(np.abs(X) ** 2 >= t); want = set((rk[idx[0]] | idx[1] | (idx[2] << 3)).tolist())
check("S3 Sink keeps exactly the top m of all candidates (entries differing)", len(want ^ set(S.key.tolist())), 0); check("S3 Sink accounts the dropped weight", abs(S.disc - a2[a2 < t].sum()), 1e-13)
print(f"  S3 the buffer did compact: start threshold raised to {out.thr:.3e}, peak {S.peak} of {a2.size} candidates", flush=True); check("S3 compaction happened (peak / candidates)", S.peak / a2.size, 0.2)
A0 = E.ASLICE; E.ASLICE = 128; S = E.State(np, U, np.complex128); S.key = S.key[:0]; S.amp = S.amp[:0]; out = E.Sink(S, m, 32 * 64, n * 64, np.complex128)
for a in range(0, n, 32): out.add(rk[a:a + 32], X[a:a + 32], (0, 3))
out.done(); check("S3 the same with adopt in many slices (entries differing)", len(want ^ set(S.key.tolist())), 0); E.ASLICE = A0; k2, d2 = S.key.copy(), S.disc
os.environ["SINK"] = "1.1"; S = E.State(np, U, np.complex128); S.key = S.key[:0]; S.amp = S.amp[:0]; out = E.Sink(S, m, 32 * 64, n * 64, np.complex128)
for a in range(0, n, 32): out.add(rk[a:a + 32], X[a:a + 32], (0, 3))
out.done(); del os.environ["SINK"]; check("S3 SINK = 1.1 (cut more often): the same entries in the same order (entries differing)", int((S.key != k2).sum()) if S.key.size == k2.size else 1, 0)
check("S3 SINK = 1.1: the same dropped weight to its last digits", abs(S.disc - d2), 1e-14)
S = E.State(np, U, np.complex128); S.key = S.key[:0]; S.amp = S.amp[:0]; out = E.Sink(S, m, 32 * 64, 40, np.complex128)    # buffer too small: the grow path
for a in range(0, n, 32): out.add(rk[a:a + 32], X[a:a + 32], (0, 3))
out.done(); check("S3 a Sink that has to grow: the same entries in the same order (entries differing)", int((S.key != k2).sum()) if S.key.size == k2.size else 1, 0)
S = E.State(np, U, np.complex128); keys = [np.arange(1000, dtype=np.int64)]; amps = [np.r_[np.full(40, 0.5 + 0j), np.full(60, 0.25 + 0j), np.zeros(900, complex)]]; t = S.adopt(keys, amps, 10)
check("S3 ties with the m-th largest are all kept", abs(int(S.key.size) - 40), 0); check("S3 threshold is the m-th largest", abs(t - 0.25), 0.0)
S = E.State(np, U, np.complex128); S.adopt([np.arange(6, dtype=np.int64)], [np.array([1, 0, 2, 0, 3, 0], dtype=complex)], 10); check("S3 below m: only the zeros go, nothing counted as discarded", abs(int(S.key.size) - 3) + S.disc, 0.0)
S = E.State(np, U, np.complex64); Xf = X.ravel().astype(np.complex64); S.adopt([np.arange(Xf.size, dtype=np.int64)], [Xf], m); check("S3 c64 weights: kept count within ties of m", abs(int(S.key.size) - m), 2)
check("S3 c64 weights: discarded weight against float64", abs(S.disc - np.sort(np.abs(X.ravel()) ** 2)[:-m].sum()), 1e-6)
# S4 and S5 share the rank runner
def rank(r, P, bar, q, m, mutate):
    sparse_comm_obj = sparse_comm.ShmComm(r, P, bar, "gate")
    if mutate: E.next_shard = lambda seq, i, nu, need, bits: list(seq[i])
    try:
        v = E.run_unit(np, C, strs[:2], m, sh, sparse_comm_obj); q.put((r, v, list(E.LAST_DISCARD), [s["over"] for s in E.LAST_STATS], [s["moved"] for s in E.LAST_STATS]))
    except FloatingPointError as e: q.put((r, "norm guard", str(e), None, None))
    except BaseException as e: q.put((r, "other: " + repr(e), None, None, None)); raise
def ranks(P, m, mutate=False):
    bar = mp.Barrier(P); q = mp.Queue(); ps = [mp.Process(target=rank, args=(r, P, bar, q, m, mutate), daemon=True) for r in range(P)]
    for p in ps: p.start()
    try: res = [q.get(timeout=600) for _ in range(P)]
    finally:
        for p in ps: p.terminate(); p.join()
    return sorted(res, key=lambda x: x[0])
with tempfile.TemporaryDirectory() as tmp:
    os.environ["SPARSE_SHM"] = tmp
    d = E.run_unit(np, C, strs[:2], N, sh); res = ranks(3, N); show("S4 three ranks m = 2^n", res[0][1], res[0][2])
    check("S4 three ranks = one rank at m = 2^n", amax(abs(np.array(res[0][1]) - np.array(d))), 1e-11); check("S4 ranks agree with each other", amax(abs(np.array(r[1]) - np.array(res[0][1])) for r in res), 0.0)
    m = int(0.1 * N); v, w = sparse(m, strs[:2]); res = ranks(3, m); show("S4 three ranks f = 0.1", res[0][1], res[0][2])
    check("S4 f = 0.1: three ranks against one, discarded weight", amax(abs(np.array(res[0][2]) - np.array(w))), 0.01); check("S4 f = 0.1: no rank lost entries of the global top m (over)", sum(sum(r[3]) for r in res), 0)
    check("S4 f = 0.1: three ranks against one, C4", amax(abs(np.array(res[0][1]) - np.array(v))), 3e-3); check("S4 the state did move between ranks (ranks that moved nothing)", sum(1 for r in res if min(r[4]) == 0), 0)
    os.environ["SLACK"] = "1"; res = ranks(4, m); del os.environ["SLACK"]; print(f"  S4 four ranks SLACK = 1: over {[r[3] for r in res]} w {res[0][2]}", flush=True); check("S4 small rank buffers: result stays near, discarded weight", amax(abs(np.array(res[0][2]) - np.array(w))), 0.05)
    os.environ["SLACK"] = "1"; os.environ["SHARD_BITS"] = "13"; res = ranks(3, m); del os.environ["SLACK"], os.environ["SHARD_BITS"]   # need 15 > 14 bits outside any pair: every shard coarse
    print(f"  S4c coarse shards, SLACK = 1: over {[r[3] for r in res]}", flush=True); check("S4c coarse shards get the global buffer: over", sum(sum(r[3]) for r in res), 0); check("S4c coarse shards, C4 against one rank", amax(abs(np.array(res[0][1]) - np.array(v))), 3e-3)
    res = ranks(3, N, mutate=True); check("S5 mutant shard on the pair: the norm guard fires (ranks that did not)", sum(1 for r in res if r[1] != "norm guard"), 0)
# S5b the over count fires in pair_step when a start threshold is far too high
init = E.Sink.__init__
def high(self, S, m, *a):
    init(self, S, m, *a)
    if S.lthr > 0: self.thr = self.thr0 = 1e3
E.Sink.__init__ = high; E.run_unit(np, C, strs[:1], int(0.3 * N), sh); E.Sink.__init__ = init
print(f"  S5 mutant start threshold: over {E.LAST_STATS[0]['over']}, kept {E.LAST_STATS[0]['kept']}", flush=True); check("S5 mutant start threshold: over stays silent (1 if it did)", int(E.LAST_STATS[0]["over"] == 0), 0)
# S5c a stale start threshold (1, above every weight) before each pair step: at m = 2^n no cut follows any step, so it must be dropped
ref = E.run_unit(np, C, strs[:2], N, sh); ps0 = E.pair_step
E.pair_step = lambda S, *a: (setattr(S, "lthr", max(S.lthr, 1.0)), ps0(S, *a))[1]; v = E.run_unit(np, C, strs[:2], N, sh); E.pair_step = ps0
check("S5c stale start threshold, m = 2^n: C4 as without it", amax(abs(np.array(v) - np.array(ref))), 0.0); check("S5c stale start threshold: over", sum(s["over"] for s in E.LAST_STATS), 0)
# S6
for off in (0, 20, 32, 52):
    for P in (4, 16):
        x = np.arange(1024, dtype=np.int64) << off; t = E.shard_dest(x, P); c = np.bincount(t, minlength=P); check(f"S6 hash, labels at bit {off}, P = {P}: fullest rank / mean", c.max() / c.mean(), 1.6); check(f"S6 hash in range, bit {off}, P = {P}", int(t.min() < 0) + int(t.max() >= P), 0)
# S8 estimators on data with a known answer: Y = Y0 (1 - w)^a and Y = Y0 + c w
import extrap_w as X
y0 = rng.normal(size=(5, 3)); w = rng.uniform(0.2, 0.9, size=(5, 3)); check("S8 one_point inverts (1 - w)^a", amax(abs(X.one_point(y0 * (1 - w) ** 0.8, w, 0.8) - y0)), 1e-12)
c = rng.normal(size=(5, 3)); w2 = w / 2; check("S8 two_point is the intercept of a line in w", amax(abs(X.two_point(y0 + c * w, w, y0 + c * w2, w2) - y0)), 1e-12)
check("S8 off is branch 0 minus the mean of the inserted branches", amax(abs(X.off(y0) - (y0[:, 0] - (y0[:, 1] + y0[:, 2]) / 2))), 1e-14)
# S9 plans; the reference is dense 3x3, so partition and relabelling differ from it and only the circuit reader, the gate matrices and program() are shared
import json, unit_plan
d, _ = dense(N, strs); g6 = sorted(unit_plan.units_of(C, "g6"), key=min); ng = sum(1 for mm in C["moments"] for o in mm if o[0] == "2q"); L = [next(i for i, u in enumerate(g6) if q in u) for q in range(C["n"])]
with tempfile.TemporaryDirectory() as tmp:
    os.environ["PT_PLANS"] = tmp; gid = unit_plan.graph_id(C); bits = rng.integers(0, 2, ng).tolist()
    for s9 in ("r6", "n6"): json.dump(dict(labels=L, bits=bits), open(os.path.join(tmp, f"{C['n']}_{gid}_{s9}.json"), "w"))
    for s9 in ("x6", "r6", "p6", "n6"):
        U, maps, sw = unit_plan.plan(C, s9); v = E.run_unit(np, C, strs, N, s9); show(f"S9 {s9} m = 2^n", v, list(E.LAST_DISCARD)); check(f"S9 {s9} = dense 3x3 at m = 2^n, gates that give their SWAP away: {sum(map(len, sw))}", amax(abs(np.array(v) - np.array(d))), 1e-11)
    check("S9 the plans do relabel (1 if x6 or r6 gives no SWAP away)", int(min(sum(map(len, unit_plan.plan(C, s9)[2])) for s9 in ("x6", "r6")) == 0), 0)
    U, maps, sw = unit_plan.plan(C, "n6"); check("S9 nK: units from the file, bits ignored, positions never change", abs(len(U) - len(g6)) + sum(map(len, sw)) + sum(1 for a in maps if a != maps[0]), 0)
    m = int(0.1 * N); check("S9 nK on the units of g6 = g6, truncated: the plan path adds nothing to a static partition", amax(abs(np.array(E.run_unit(np, C, strs, m, "n6")) - np.array(E.run_unit(np, C, strs, m, "g6")))), 1e-9)
    plan0 = E.plan
    E.plan = lambda C, s: (lambda U, M, S: (U, M, [set() for _ in S]))(*plan0(C, s)); v = E.run_unit(np, C, strs, N, "x6"); E.plan = plan0; print(f"  S9 mutant positions exchange, the gate keeps its SWAP: differs by {amax(abs(np.array(v) - np.array(d))):.3e}", flush=True); check("S9 mutant 1 is seen (1 if it stayed within 1e-6)", int(amax(abs(np.array(v) - np.array(d))) < 1e-6), 0)
    E.plan = lambda C, s: (lambda U, M, S: (U, [M[0]] * len(M), S))(*plan0(C, s)); v = E.run_unit(np, C, strs, N, "x6"); E.plan = plan0; print(f"  S9 mutant the gate gives its SWAP away, positions stay: differs by {amax(abs(np.array(v) - np.array(d))):.3e}", flush=True); check("S9 mutant 2 is seen (1 if it stayed within 1e-6)", int(amax(abs(np.array(v) - np.array(d))) < 1e-6), 0)
done()
