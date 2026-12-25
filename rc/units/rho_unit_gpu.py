#!/usr/bin/env python3
"""Co-moving qubit units on a GPU, dense state: the algorithm of rho_unit.py with the state tensor on the device (cupy) while the frames and the
d x d eigenproblems of the reduced density matrices stay on the host. Memory is 2^n amplitudes plus work space; for 36 qubits and more
use rho_unit_sparse.py. The exact reference is the same code with m = 2^n (no truncation). One process per GPU; the circuits are dealt
round-robin to the GPUs of GPUS. rho_unit_branch.py splits the work by branches instead.
usage: python rho_unit_gpu.py nq
env:   GZIP, UNITS (";"-separated, e.g. "2x2;3x3"; shapes in rho_unit.py), PT_M (comma list), NCIRC (50), NSAMP (20), GPUS ("0"), TSV (output table)
       CIRC=a:b       only circuits a..b-1 (one slice per node; merge the tables afterwards)
       DTYPE          c128 (default) | c64: precision of the state tensor (frames, eigenproblems and readout stay complex128); c64 halves memory
       CHUNK_AXES=k   gates and density matrices on 2^k slices of the tensor, which saves work space (default 0)
       FAST_FRAME=1   single gates act on the frame's own axes (d^2 instead of d^3 operations);   GPU_EIGH=d  eigenproblems of dimension >= d on the GPU
       PUB_EXACT=1    Google's published off-diagonal values as the exact reference;   EXACT_TSV  exact values from an earlier table
       ALLOW_CPU=1    numpy when cupy is missing (local checks); without it a missing cupy is an error
       NANCHECK=1     stop at the first non-finite state or frame;   GROUPSTAT=1  record the label statistics after every cut"""
import os, sys, re, time, itertools, numpy as np
from multiprocessing import Process, Queue
from google_circ import load, published_offdiag, PX, PY, PZ
from rho_table import pear, snr
from rho_google import program
from rho_unit import units_of, unit_schedule, embed, apply_axes

def run_unit(xp, C, strings, m, shape):
    n, qm = C["n"], C["qm"]; N = 1 << n; ops = program(C); UA, UB = unit_schedule(C, shape); d = C["d"]; out = []
    def layout(Us): return Us, {q: (i, j) for i, g in enumerate(Us) for j, q in enumerate(g)}, [[n - 1 - q for q in g] for g in Us]
    U, uof, ax = layout(UA)
    CH = int(os.environ.get("CHUNK_AXES", "0"))                         # memory-lean: work on 2^CH slices along axes not involved
    FAST = os.environ.get("FAST_FRAME") == "1"; GEIGH = int(os.environ.get("GPU_EIGH", "0"))   # opt-in, default off (gates and fixed numbers)
    def fmul(G, pos, Fu, k):                                          # embed(G, pos, k) @ Fu: G on the row axes pos of Fu (cost 2^|pos| d^2, not d^3)
        if not FAST: return embed(G, pos, k) @ Fu
        return apply_axes(Fu.reshape([2] * k + [Fu.shape[1]]), G, list(pos)).reshape(Fu.shape)
    def eig_desc(rho):                                                # eigenvectors of the unit rdm, descending; GPU_EIGH = d: on the GPU from d on
        if GEIGH and xp is not np and rho.shape[0] >= GEIGH:
            _, W = xp.linalg.eigh(xp.asarray(rho))
            if bool(xp.isfinite(W).all()) and float(xp.abs(W.conj().T @ W - xp.eye(W.shape[0])).max()) < 1e-8: return W[:, ::-1].get()
            EIGH_FALLBACK[0] += 1                                     # cusolver can return non-finite vectors for a finite,
                                                                      # rank-deficient rdm, or finite but not orthonormal ones (a
                                                                      # non-unitary rotation, which blows up the norm): redo it on
                                                                      # the host
        _, W = np.linalg.eigh(rho); return W[:, ::-1]
    def slices(axes):
        free = [a for a in range(n) if a not in axes][:CH]
        for idx in itertools.product((0, 1), repeat=len(free)):
            sl = [slice(None)] * n
            for a, i in zip(free, idx): sl[a] = i
            yield tuple(sl), [a - sum(1 for f in free if f < a) for a in axes]
    def app(T, G, axes):
        if CH == 0: return app_full(T, G, axes)
        for sl, sax in slices(axes): T[sl] = app_full(T[sl], G, sax)
        return T
    def rdm(T, axes):
        d = 1 << len(axes); rho = xp.zeros((d, d), dtype=xp.complex128)
        for sl, sax in (slices(axes) if CH else [(Ellipsis, axes)]):
            X = xp.moveaxis(T[sl], sax, list(range(len(sax)))).reshape(d, -1); rho += (X @ X.conj().T).astype(xp.complex128)
        return rho
    BLK = 1 << 26
    def a2_of(vb): return xp.abs(vb).astype(xp.float64) ** 2           # float64: in c64, |v|^2 underflows to 0 below 1e-19
    def cut(v, m):
        # keep the entries with |v|^2 >= the m-th largest |v|^2 (as np.partition / topm_set) without a full-size copy: one pass bins
        # |v|^2 by its float64 exponent (frexp), the bin holding the m-th largest is found from the top, and only that bin is partitioned
        blocks = [v[i:i + BLK] for i in range(0, v.size, BLK)]; NB = 2200; OFF = 1100
        hist = xp.zeros(NB, dtype=xp.int64)
        for b in blocks:
            a2 = a2_of(b); e = xp.frexp(a2)[1].astype(xp.int64) + OFF; e[a2 == 0] = 0; hist += xp.bincount(e, minlength=NB)[:NB]
        h = hist.get() if xp is not np else hist; h[0] = 0; c = np.cumsum(h[::-1])[::-1]       # c[e] = #entries in bins >= e
        if c[1] <= m:                                                 # fewer than m entries of nonzero weight: nothing to cut, but entries whose
            for b in blocks: b[a2_of(b) == 0] = 0                     # |v|^2 underflows to 0 (|v| < ~1e-162; seen after a host redo of eigh)
            return 0                                                  # are zeroed: they carry no weight and must not count as kept
        eb = int(np.nonzero(c >= m)[0].max()); above = int(c[eb + 1]) if eb + 1 < NB else 0; need = m - above   # m-th largest lies in bin eb
        vals = xp.concatenate([(lambda a2, e: a2[e == eb])(a2_of(b), xp.frexp(a2_of(b))[1].astype(xp.int64) + OFF) for b in blocks])
        thr = float(xp.partition(vals, vals.size - need)[vals.size - need])
        for b in blocks: a2 = a2_of(b); DISC[0] += float(a2[a2 < thr].sum()); b[a2 < thr] = 0
        return int(xp.count_nonzero(vals == thr))                    # entries tied with the m-th largest: all are kept (as np.partition)
    def app_full(T, G, axes):                                         # G (host or device) on tensor axes; axes[0] = highest bit
        k = len(axes); T = xp.moveaxis(T, axes, list(range(k))); sh = T.shape
        T = (xp.asarray(G, dtype=T.dtype) @ T.reshape(1 << k, -1)).reshape(sh); return xp.ascontiguousarray(xp.moveaxis(T, list(range(k)), axes))
    DISC = [0.0]; LAST_DISCARD.clear()
    for st in strings:
        U, uof, ax = layout(UA); DISC[0] = 0.0
        T = xp.zeros([2] * n, dtype=DT(xp)); T.reshape(-1)[0] = 1.0; F = [np.eye(1 << len(g), dtype=complex) for g in U]
        def frame1(G, q):
            u, j = uof[q]; F[u] = fmul(G, [j], F[u], len(U[u]))
        NAN = os.environ.get("NANCHECK") == "1"
        GSTAT = GROUPSTAT if os.environ.get("GROUPSTAT") == "1" else None
        for oi, op in enumerate(ops):
            if NAN:                                                     # diagnostic: first non-finite state or frame, with its place
                bad = [u for u in range(len(U)) if not np.isfinite(F[u]).all()]
                if bad or not bool(xp.isfinite(T).all()): raise FloatingPointError(f"non-finite before op {oi} {op[:2]}: frames {bad}, state finite {bool(xp.isfinite(T).all())}")
            if op[0] == "P" and UA is not UB:                         # units switch at the insertion slots (sK): state to bare coordinates
                for u in range(len(U)): T = app(T, F[u], ax[u])       # (exact), new units with identity frames
                U, uof, ax = layout(UB if U is UA else UA); F = [np.eye(1 << len(g), dtype=complex) for g in U]
            if op[0] == "m":
                gates = C["moments"][op[1]]; cross = False
                for g in (reversed(gates) if op[2] else gates):
                    G = g[1].conj().T if op[2] else g[1]
                    if g[0] == "1q": frame1(G, g[2]); continue
                    (ua, ja), (ub, jb) = uof[g[2]], uof[g[3]]
                    if ua == ub: F[ua] = fmul(G, [ja, jb], F[ua], len(U[ua])); continue
                    T = app(T, F[ua], ax[ua]); T = app(T, F[ub], ax[ub]); T = app(T, G, [n - 1 - g[2], n - 1 - g[3]])
                    T = app(T, F[ua].conj().T, ax[ua]); T = app(T, F[ub].conj().T, ax[ub]); cross = True
                if cross and m < N:
                    for u, g in enumerate(U):
                        rho = rdm(T, ax[u])
                        rho = rho.get() if xp is not np else rho
                        Wr = eig_desc(rho); T = app(T, Wr.conj().T, ax[u])
                        F[u] = (xp.asarray(F[u]) @ xp.asarray(Wr)).get() if GEIGH and xp is not np and Wr.shape[0] >= GEIGH else F[u] @ Wr
                    T = xp.ascontiguousarray(T); v = T.reshape(-1)
                    assert (np.shares_memory(v, T) if xp is np else v.data.ptr == T.data.ptr)   # the cut must land on T, not on a copy
                    ties = cut(v, m)
                    nz = int(xp.count_nonzero(v)); assert nz <= m + ties, (nz, m, ties)   # c64 at 2^31 entries: ~100 ties per value
                    if GSTAT is not None:                             # diagnostic: per unit, the number G of distinct labels on the other units
                        idx = xp.flatnonzero(v).astype(xp.int64)       # (bit q of the flat index = qubit q); the sparse rotation cost ~ G d^2
                        mk = [sum(1 << q for q in g) for g in U]
                        pairs = sorted({tuple(sorted((uof[o[2]][0], uof[o[3]][0]))) for mm in C["moments"] for o in mm if o[0] == "2q" and uof[o[2]][0] != uof[o[3]][0]})
                        GSTAT.append((oi, nz, [int(xp.unique(idx & ~xp.int64(k)).size) for k in mk],
                                      {p: int(xp.unique(idx & ~xp.int64(mk[p[0]] | mk[p[1]])).size) for p in pairs}))
            elif op[0] == "P":
                if st is not None:
                    for q, p in enumerate(st[op[1]]):
                        if p: frame1((PX, PY, PZ)[p - 1], q)
            elif op[0] == "X":
                for q in C["bf"]: frame1(PX, q)
            else: frame1(PZ, qm)
        u, j = uof[qm]; Mf = F[u].conj().T @ embed(PZ, [j], len(U[u])) @ F[u]
        rho = rdm(T, ax[u]); rho = rho.get() if xp is not np else rho; out.append(float(np.trace(Mf @ rho).real))
        kept = float(np.trace(rho).real)                              # every step is unitary or a cut: kept + discarded weight = 1
        if abs(kept + DISC[0] - 1) > 1e-3: raise FloatingPointError(f"norm not conserved: kept {kept:.6g} + discarded {DISC[0]:.6g} != 1")
        LAST_DISCARD.append(DISC[0])   # <M> = Tr(M rho), rho_ij = sum x_i x_j*
    return out

GROUPSTAT = []                                                       # GROUPSTAT=1: (op index, kept, G per unit) after every cut
LAST_DISCARD = []                                                     # discarded weight (sum of cut |v|^2) per branch of the last run_unit call
EIGH_FALLBACK = [0]                                                   # GPU_EIGH: host recomputations (see eig_desc)
NSAMP = int(os.environ.get("NSAMP", "20")); UNITS = os.environ.get("UNITS", "2x2").split(";")
DT = lambda xp: {"c128": xp.complex128, "c64": xp.complex64}[os.environ.get("DTYPE", "c128")]
def worker(gpu, ks, nq, PT_M, exact, q):
    try: work(gpu, ks, nq, PT_M, exact, q)
    except BaseException as e:                                        # a dead worker must not leave the parent waiting forever
        q.put(('ERROR', gpu, repr(e))); raise
def backend(gpu):
    """cupy on GPU gpu; numpy only when ALLOW_CPU=1 (a broken cupy on a GPU node must not silently turn a production run into a CPU run)"""
    try:
        import cupy as xp; xp.cuda.Device(gpu).use(); return xp
    except ImportError:
        if os.environ.get("ALLOW_CPU") != "1": raise RuntimeError("cupy not importable; set ALLOW_CPU=1 for a numpy run")
        print("# numpy backend (ALLOW_CPU=1)", flush=True); return np
def work(gpu, ks, nq, PT_M, exact, q):
    xp = backend(gpu)
    for k in ks:
        C = load(nq, k); rng = np.random.default_rng(4242 + k); t0 = time.time()
        strings = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(NSAMP)]; out = {}
        def put(tag, vals): out[f"C4_{tag}"] = vals[0]; out[f"off_{tag}"] = vals[0] - float(np.mean(vals[1:]))
        if k in exact: out["C4_exact"], out["off_exact"] = exact[k]
        else: put("exact", run_unit(xp, C, strings, 1 << C["n"], "1x1"))
        for sh in UNITS:
            for m in PT_M: put(f"u{sh}_{m}", run_unit(xp, C, strings, m, sh))
            out[f"frame_{sh}"] = sum(4 ** len(g) for g in units_of(C, sh))
        q.put((k, C["n"], out)); print(f"  circuit {k} on GPU {gpu}: {time.time() - t0:.0f} s", flush=True)

if __name__ == "__main__":
    nq = int(sys.argv[1]); NC = int(os.environ.get("NCIRC", "50")); GPUS = [int(x) for x in os.environ.get("GPUS", "0").split(",")]
    PT_M = [int(float(x)) for x in os.environ.get("PT_M", "").split(",") if x]
    exact = {}
    if os.environ.get("PUB_EXACT"):
        exact = {k: (float("nan"), float(v)) for k, v in enumerate(published_offdiag(nq)[:NC])}
    if os.environ.get("EXACT_TSV"):
        import csv
        for r in csv.DictReader(open(os.environ["EXACT_TSV"]), delimiter="\t"):
            if "C4_exact" in r: exact[int(r["circuit"])] = (float(r["C4_exact"]), float(r["off_exact"]))
    print(f"# rho_unit_gpu {nq}q circuits {NC} NSAMP {NSAMP} UNITS {UNITS} PT_M {PT_M} GPUS {GPUS} exact reused {len(exact)}", flush=True)
    a_, b_ = (int(x) for x in os.environ.get("CIRC", f"0:{NC}").split(":")); KS = list(range(a_, min(b_, NC)))
    q = Queue(); ps = [Process(target=worker, args=(g, KS[i::len(GPUS)], nq, PT_M, exact, q)) for i, g in enumerate(GPUS)]
    for p in ps: p.start()
    res = []
    for _ in range(len(KS)):
        r = q.get()
        if r[0] == 'ERROR': print(f'@@FAILED@@ worker on GPU {r[1]}: {r[2]}', flush=True); [p.terminate() for p in ps]; sys.exit(1)
        res.append(r)
    res = sorted(res); [p.join() for p in ps]
    n = res[0][1]; keys = [x for x in res[0][2] if not x.startswith("frame_")]; pub = published_offdiag(nq)[KS]
    if os.environ.get("TSV"):
        with open(os.environ["TSV"], "w") as f:
            f.write("circuit\tpublished\t" + "\t".join(keys) + "\n")
            for (k, _, o), p in zip(res, pub): f.write(f"{k}\t{p:.12e}\t" + "\t".join(f"{o[x]:.12e}" for x in keys) + "\n")
    if len(KS) < 3: print("# fewer than 3 circuits: no statistics"); sys.exit(0)
    E = np.array([o["off_exact"] for _, _, o in res]); print(f"  dim 2^{n}; off exact mean {E.mean():+.4f} sd {E.std():.4f}; corr(exact, published) {pear(E, pub):.4f}")
    for key in keys:
        if not key.startswith("off_") or key.endswith("exact"): continue
        Y = np.array([o[key] for _, _, o in res]); r = pear(E, Y); m = int(key.split("_")[-1]); sh = key[5:].rsplit("_", 1)[0]
        fr = res[0][2][f"frame_{sh}"]; par = m + fr
        print(f"    {key[4:]:20s} m {m:>10d}  params {par:>10d} ({par / (1 << n):6.2%}, frames {fr})  rho {r:+.3f}  SNR {snr(r):.2f}", flush=True)
    print("# done", flush=True)
