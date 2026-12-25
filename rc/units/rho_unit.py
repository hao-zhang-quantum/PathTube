#!/usr/bin/env python3
"""Co-moving qubit units, CPU reference (dense state). A unit is a block of qubits on the device grid that carries one d x d frame F_u, d = 2^(qubits
in the unit); its columns are the unit's basis states in bare coordinates, and the physical state is sum_c c ⊗_u F_u|c_u>. pt_layer_pfno of
rho_google.py is the special case of one qubit per unit.
One step: single-qubit gates, two-qubit gates inside a unit, Pauli insertions, the butterfly X and the middle Z only update frames
(F_u <- G F_u: free, no spreading). A two-qubit gate between units u, w applies F_u, F_w to the coefficients (to bare unit coordinates),
the 4x4 gate on its two qubits, then F_u^dag, F_w^dag, at cost ~ (d_u + d_w) 2^n. After every moment with such a gate each unit is
rotated to the eigenbasis of its reduced density matrix (c <- W^dag c, F_u <- F_u W) and the m largest |c|^2 are kept.
Readout F_u^dag Z_m F_u on the unit of the measured qubit. Parameters = m + sum_u d_u^2 (frames), printed with every result.
Unit shapes (also used by the other engines):
  HxW, HxW+R,C   blocks of H rows x W columns of the grid, tiling offset R, C;   site = 1x1, dimer = 1x2, plaq = 2x2
  gK             units of at most K qubits from the gate graph (graph_units);    aK = gK annealed further on all gates
  sK             annealed separately for the two halves of U; only rho_unit_gpu.py switches units, here sK uses the first half's units
m = 2^n reproduces the exact C4 of every branch, and 1x1 reproduces pt_layer_pfno at the same m (gates U1, U2).
usage: python rho_unit.py nq nproc
env:   GZIP, UNITS (plaq,dimer,site; ";"-separated when a shape has an offset), PT_M (comma list), NCIRC (50), NSAMP (20), TSV (output table),
       EXACT_TSV (an earlier table with C4_exact / off_exact of the same circuits and strings: skips the dense reference),
       GATE (1: also the comparison with pfno and with m = 2^n)"""
import os, sys, re, time, numpy as np
from multiprocessing import Pool
from google_circ import load, published_offdiag, PX, PY, PZ
from rho_table import topm_set, pear, snr
from rho_google import program, run_pt, run_pf

def graph_units(C, K):
    """units from the gate graph of U: qubits are vertices, the number of two-qubit gates between two qubits is
    the edge weight. Start from every rectangular block tiling HxW+R,C with H W <= K (all offsets), refine each by the best
    single-qubit move or pair swap that lowers the number of cross-unit gates without a unit exceeding K, until none helps; keep the
    tiling with the fewest cross-unit gates (ties: fewer units, then the first in the enumeration). Deterministic; never worse than
    the best rectangular tiling."""
    w = {}
    for m in C["moments"]:
        for o in m:
            if o[0] == "2q": e = tuple(sorted((o[2], o[3]))); w[e] = w.get(e, 0) + 1
    adj = [dict() for _ in range(C["n"])]
    for (x, y), c in w.items(): adj[x][y] = c; adj[y][x] = c
    def cut(lab): return sum(c for (x, y), c in w.items() if lab[x] != lab[y])
    def refine(lab):
        lab = list(lab)
        while True:
            size = {}
            for q, l in enumerate(lab): size[l] = size.get(l, 0) + 1
            to = lambda q, l: sum(c for r, c in adj[q].items() if lab[r] == l)
            best = (0, None)
            for q in range(C["n"]):
                if size[lab[q]] == 1: continue
                for l in size:
                    if l != lab[q] and size[l] < K:
                        g = to(q, l) - to(q, lab[q])
                        if g > best[0]: best = (g, ("move", q, l))
                for r in range(q + 1, C["n"]):
                    if lab[r] != lab[q]:
                        lq, lr = lab[q], lab[r]; g = to(q, lr) - to(q, lq) + to(r, lq) - to(r, lr) - 2 * adj[q].get(r, 0)
                        if g > best[0]: best = (g, ("swap", q, r))
            if best[1] is None: return lab
            if best[1][0] == "move": lab[best[1][1]] = best[1][2]
            else: _, q, r = best[1]; lab[q], lab[r] = lab[r], lab[q]
    best = None
    for h in range(1, K + 1):
        for wd in range(1, K // h + 1):
            for r0 in range(h):
                for c0 in range(wd):
                    U = units_of(C, f"{h}x{wd}+{r0},{c0}"); lab = [0] * C["n"]
                    for i, u in enumerate(U):
                        for q in u: lab[q] = i
                    lab = refine(lab); key = (cut(lab), len(set(lab)))
                    if best is None or key < best[0]: best = (key, lab)
    lab = best[1]; return [sorted(q for q in range(C["n"]) if lab[q] == l) for l in sorted(set(lab), key=lambda l: lab.index(l))]

def _anneal(C, lab, gates, K, steps=20000, seeds=(0, 1, 2, 3)):
    """simulated annealing on unit labels (moves to a neighbour's unit, pair swaps; no unit above K qubits), lowest cross-unit gate
    count over the fixed seeds; deterministic"""
    n = C["n"]; adj = [[] for _ in range(n)]
    for a, b in gates: adj[a].append(b); adj[b].append(a)
    cut = lambda L: sum(1 for a, b in gates if L[a] != L[b]); best = (cut(lab), list(lab))
    for seed in seeds:
        rng = np.random.default_rng(seed); L = list(lab); size = {}
        for l in L: size[l] = size.get(l, 0) + 1
        cur = cut(L)
        for t in range(steps):
            T = 1.0 * (1 - t / steps) + 1e-3; q = int(rng.integers(n))
            if rng.random() < 0.5:
                l = L[adj[q][int(rng.integers(len(adj[q])))]] if adj[q] else L[int(rng.integers(n))]
                if l == L[q] or size[l] >= K or size[L[q]] == 1: continue
                dc = sum(1 for r in adj[q] if L[r] == L[q]) - sum(1 for r in adj[q] if L[r] == l)
                if dc <= 0 or rng.random() < np.exp(-dc / T): size[L[q]] -= 1; size[l] += 1; L[q] = l; cur += dc
            else:
                r = int(rng.integers(n))
                if L[r] == L[q]: continue
                lq, lr = L[q], L[r]; L[q], L[r] = lr, lq; c2 = cut(L)
                if c2 - cur <= 0 or rng.random() < np.exp(-(c2 - cur) / T): cur = c2
                else: L[q], L[r] = lq, lr
            if cur < best[0]: best = (cur, list(L))
    L = best[1]; return [sorted(q for q in range(n) if L[q] == l) for l in sorted(set(L), key=L.index)]

def unit_schedule(C, shape):
    """(units for moments < d, units for moments >= d). aK: the gK partition annealed on all gates; sK: annealed separately on the
    gates of U[:d] and of U[d:] (the engine switches units at the insertion slots); other shapes: the same units in both halves"""
    m = re.fullmatch(r"([as])(\d+)", shape)
    if not m: U = units_of(C, shape); return U, U
    K = int(m.group(2)); U0 = graph_units(C, K); lab = [0] * C["n"]
    for i, u in enumerate(U0):
        for q in u: lab[q] = i
    g = lambda lo, hi: [(o[2], o[3]) for mm in C["moments"][lo:hi] for o in mm if o[0] == "2q"]
    L, d = len(C["moments"]), C["d"]
    if m.group(1) == "a": U = _anneal(C, lab, g(0, L), K); return U, U
    return _anneal(C, lab, g(0, d), K), _anneal(C, lab, g(d, L), K)

def units_of(C, shape):
    shape = {"plaq": "2x2", "dimer": "1x2", "site": "1x1"}.get(shape, shape)
    if re.fullmatch(r"g\d+", shape): return graph_units(C, int(shape[1:]))
    if re.fullmatch(r"[as]\d+", shape): return unit_schedule(C, shape)[0]
    h, w, _, r0, c0 = re.fullmatch(r"(\d+)x(\d+)(\+(\d+),(\d+))?", shape).groups(); h, w, r0, c0 = int(h), int(w), int(r0 or 0), int(c0 or 0)
    rc = C["qubits"]; rm = min(r for r, _ in rc); cm = min(c for _, c in rc); key = lambda r, c: ((r - rm + r0) // h, (c - cm + c0) // w)
    groups = {}
    for q, (r, c) in enumerate(rc): groups.setdefault(key(r, c), []).append(q)
    return [sorted(g) for _, g in sorted(groups.items())]
def apply_axes(T, G, axes):                                          # G (2^k x 2^k) on tensor axes; axes[0] = highest bit of G's index
    k = len(axes); T = np.moveaxis(T, axes, range(k)); sh = T.shape
    T = (G @ T.reshape(1 << k, -1)).reshape(sh); return np.moveaxis(T, range(k), axes)
def embed(G, pos, k):                                                # gate on unit positions pos (pos[0] = first listed = higher bit)
    d = 1 << k; return apply_axes(np.eye(d, dtype=complex).reshape([2] * k + [d]), G, list(pos)).reshape(d, d)
def run_unit(C, strings, m, shape):
    n, qm = C["n"], C["qm"]; N = 1 << n; ops = program(C); U = units_of(C, shape)
    uof = {q: (i, j) for i, g in enumerate(U) for j, q in enumerate(g)}; ax = [[n - 1 - q for q in g] for g in U]; out = []
    for st in strings:
        T = np.zeros([2] * n, complex); T.flat[0] = 1.0; F = [np.eye(1 << len(g), dtype=complex) for g in U]
        def frame1(G, q):
            u, j = uof[q]; F[u] = embed(G, [j], len(U[u])) @ F[u]
        for op in ops:
            if op[0] == "m":
                gates = C["moments"][op[1]]; cross = False
                for g in (reversed(gates) if op[2] else gates):
                    G = g[1].conj().T if op[2] else g[1]
                    if g[0] == "1q": frame1(G, g[2]); continue
                    (ua, ja), (ub, jb) = uof[g[2]], uof[g[3]]
                    if ua == ub: F[ua] = embed(G, [ja, jb], len(U[ua])) @ F[ua]; continue
                    T = apply_axes(T, F[ua], ax[ua]); T = apply_axes(T, F[ub], ax[ub])             # to bare unit coordinates
                    T = apply_axes(T, G, [n - 1 - g[2], n - 1 - g[3]])
                    T = apply_axes(T, F[ua].conj().T, ax[ua]); T = apply_axes(T, F[ub].conj().T, ax[ub]); cross = True
                if cross and m < N:
                    for u, g in enumerate(U):                         # co-moving: rotate each unit to its rdm eigenbasis
                        X = np.moveaxis(T, ax[u], range(len(g))).reshape(1 << len(g), -1); rho = X @ X.conj().T
                        _, Wr = np.linalg.eigh(rho); Wr = Wr[:, ::-1]; T = apply_axes(T, Wr.conj().T, ax[u]); F[u] = F[u] @ Wr
                    T = np.ascontiguousarray(T); v = T.reshape(-1); assert np.shares_memory(v, T)   # the cut must act on T itself:
                    kk = topm_set(np.abs(v) ** 2, m)                                                   # reshape of a moveaxis view is a copy
                    if kk is not None: v[~kk] = 0; assert np.count_nonzero(T) <= m + 64, np.count_nonzero(T)
            elif op[0] == "P":
                if st is not None:
                    for q, p in enumerate(st[op[1]]):
                        if p: frame1((PX, PY, PZ)[p - 1], q)
            elif op[0] == "X":
                for q in C["bf"]: frame1(PX, q)
            else: frame1(PZ, qm)
        u, j = uof[qm]; Mf = F[u].conj().T @ embed(PZ, [j], len(U[u])) @ F[u]
        out.append(float(np.vdot(T, apply_axes(T, Mf, ax[u])).real))
    return out

NSAMP = int(os.environ.get("NSAMP", "20")); _u = os.environ.get("UNITS", "plaq,dimer,site"); UNITS = _u.split(";") if ";" in _u else _u.split(",")
EXACT = {}
if os.environ.get("EXACT_TSV"):
    import csv
    for r in csv.DictReader(open(os.environ["EXACT_TSV"]), delimiter="\t"): EXACT[int(r["circuit"])] = (float(r["C4_exact"]), float(r["off_exact"]))
def task(a):
    nq, k, PT_M = a; C = load(nq, k); rng = np.random.default_rng(4242 + k)               # same strings as rho_google.py
    strings = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(NSAMP)]; out = {}
    def put(tag, vals): out[f"C4_{tag}"] = vals[0]; out[f"off_{tag}"] = vals[0] - float(np.mean(vals[1:]))
    if EXACT: out["C4_exact"], out["off_exact"] = EXACT[k]
    else: put("exact", run_pt(C, strings, 1 << C["n"], "block"))
    if os.environ.get("GATE"):
        for sh in UNITS:
            ex = run_unit(C, strings, 1 << C["n"], sh); out[f"gate_full_{sh}"] = max(abs(x - y) for x, y in zip(ex, run_pt(C, strings, 1 << C["n"], "block")))
        for m in PT_M:
            a_ = run_unit(C, strings, m, "site"); b_ = run_pf(C, strings, m, True); out[f"gate_site_pfno_{m}"] = max(abs(x - y) for x, y in zip(a_, b_))
    for sh in UNITS:
        t0 = time.time()
        for m in PT_M: put(f"u{sh}_{m}", run_unit(C, strings, m, sh))
        out[f"time_{sh}"] = time.time() - t0; out[f"frame_{sh}"] = sum(4 ** len(g) for g in units_of(C, sh))
    return k, C["n"], out, [len(g) for g in units_of(C, "plaq")]

if __name__ == "__main__":
    nq, nproc = int(sys.argv[1]), int(sys.argv[2]); NC = int(os.environ.get("NCIRC", "50"))
    PT_M = [int(float(x)) for x in os.environ.get("PT_M", "39321,78643,131072").split(",")]
    print(f"# rho_unit {nq}q circuits {NC} NSAMP {NSAMP} UNITS {UNITS} PT_M {PT_M} GATE {bool(os.environ.get('GATE'))}", flush=True)
    with Pool(nproc) as pool: res = pool.map(task, [(nq, k, PT_M) for k in range(NC)])
    n = res[0][1]; keys = [x for x in res[0][2] if not x.startswith(("gate", "time_", "frame_"))]; pub = published_offdiag(nq)[:NC]
    print(f"  plaquette unit sizes (circuit 0): {res[0][3]}")
    for g in [x for x in res[0][2] if x.startswith("gate")]: print(f"  {g}: max over circuits {max(o[g] for _, _, o, _ in res):.2e}")
    if os.environ.get("TSV"):
        with open(os.environ["TSV"], "w") as f:
            f.write("circuit\tpublished\t" + "\t".join(keys) + "\n")
            for (k, _, o, _), p in zip(res, pub): f.write(f"{k}\t{p:.12e}\t" + "\t".join(f"{o[x]:.12e}" for x in keys) + "\n")
    E = np.array([o["off_exact"] for _, _, o, _ in res]); print(f"  dim 2^{n}; corr(exact, published) {pear(E, pub):.4f}")
    for key in keys:
        if not key.startswith("off_") or key.endswith("exact"): continue
        Y = np.array([o[key] for _, _, o, _ in res]); r = pear(E, Y); m = int(key.split("_")[-1]); sh = key[5:].rsplit("_", 1)[0]
        fr = res[0][2][f"frame_{sh}"]; par = m + fr
        print(f"    {key[4:]:20s} m {m:>9d}  params {par:>9d} ({par / (1 << n):6.2%}, frames {fr})  rho {r:+.3f}  SNR {snr(r):.2f}", flush=True)
    for sh in UNITS: print(f"  time {sh}: {np.mean([o[f'time_{sh}'] for _, _, o, _ in res]):.0f} s per circuit")
    print("# done", flush=True)
