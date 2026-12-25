#!/usr/bin/env python3
"""Rule F: rule D whose frozen field can be flipped by the butterfly and by the measurement operator. With LAM=0 it is rule D with signs
indexed by gate, and its run mode (with KEPT, NEG, and a safe rerun) is the direct state-vector route for rule-D values up to about W = 33.

Rule D (wl21.py) replaces a dropped worldline b on a cut gate by a classical field exp(i J s z_k) on the kept worldline k, with the
same sign s in all eight traversals of the gate (four echoes, forward and backward). Tracing b out exactly gives the same field
only while the operators that sit between two traversals commute with z_b:
  forward and backward traversal of one echo are separated by the butterfly carried back to just after the gate, B_later;
  the backward traversal of echo 1 and the forward traversal of echo 2 are separated by the measurement operator carried forward
  to just before the gate, M_early.
For the part of B_later (M_early) that anticommutes with z_b the second traversal sees the opposite sign. Rule F samples that:
  s_f1 = s,  s_b1 = s_f1 e_X1,  s_f2 = s_b1 e_Z,  s_b2 = s_f2 e_X2,   e = -1 with probability pX, pZ, pX of the gate,
and the bra uses the mirrored signs, so every sample is <phi|Z_m|phi> of a normalised state (one state vector, as rule D).
pX (pZ) = weight of X or Y on the qubit of b in B_later (M_early), from mean-field Pauli-weight dynamics of the full circuit
(weights(): every gate moves squared Pauli amplitudes, qubits treated as independent). Outside the geometric cones the weights are
exactly zero, and a cut gate that the measurement cone has not reached is unchanged by its flips (gate GF3).
FLIP=mf: p = LAM * weight;  FLIP=bin: p = LAM / 2 inside the geometric cone;  LAM = 0 is rule D with gate-indexed signs.
LINKS=xz (default) | x | z selects which flips are sampled; a trailing c (xc, xzc) uses the same butterfly flip in both echoes.

modes:  gate n k W      GF1 no flips = wl21 rule D;  GF2 GPU c128/c64 vs dense qubit-space reference with four modified circuits;
                        GF3 flips forced on the cut gates outside the measurement cone / outside the butterfly cone change nothing
        run  n W k0 k1  one JSON line per circuit (C4 per branch, off, off per sign sample, flip statistics)
        info n W        cut gates, flip probabilities (CPU only)
env: GZIP or GCACHE (circuits), GPU, DT c64 | c128, NP (default 4), OUT, SIGNS (default 8), SEED0 (default 1000), FLIP, LAM (default 1), LINKS,
     SEED (gate), NEG=1 (every base sign negated: the antithetic partner of the same seed; recorded as neg in each JSON line),
     KEPT (run mode: comma-separated kept worldlines, len = W, default wl21 residence order; recorded as kept_set)
run mode appends to OUT/vals.jsonl (OUT must exist) and skips a circuit already there; a file holding any record with other settings (kept
set request included) is refused (@@SETTINGS_MISMATCH@@, naming the field; exit 3), so a rerun neither duplicates nor mixes records. A
record without one of these fields (kept_req, in files of versions before dev2.3) counts as a mismatch: write into a new OUT."""
import os, sys, json, time, copy, numpy as np
from google_circ import load, PX, PY, PZ, apply_moments, pauli_string
from rho_table import ap1

PAULI = (np.eye(2, dtype=complex), PX, PY, PZ)
B1 = np.array(PAULI); B2 = np.array([np.kron(p, q) for p in PAULI for q in PAULI])

def transfer(G, back):
    """Pauli-weight transfer T[out, in] = |tr(P_out A P_in A^dag)|^2 / dim^2, A = G (M -> G M G^dag) or G^dag (B -> G^dag B G);
    two-qubit index = 4 * (Pauli on the first listed qubit) + (Pauli on the second)"""
    A = G.conj().T if back else G; Bs = B1 if G.shape[0] == 2 else B2
    X = np.einsum("ab,ibc,dc->iad", A, Bs, A.conj())
    T = np.abs(np.einsum("oab,iab->oi", Bs.conj(), X) / G.shape[0]) ** 2
    T[T < 1e-24] = 0                                                  # rounding noise would leak weight out of the light cone
    assert np.allclose(T.sum(0), 1, atol=1e-9); return T

def weights(C):
    """mean-field marginals: wM[t][q] = weight of X or Y on qubit q in Z_m carried forward through moments 0..t-1,
    wB[t][q] = the same in the butterfly X carried backward through moments L-1..t (wB[L] = the butterfly itself)"""
    n, L = C["n"], len(C["moments"]); cache = {}
    def tr(G, back):
        key = (id(G), back)
        if key not in cache: cache[key] = transfer(G, back)
        return cache[key]
    def step(p, ops, back):
        for o in ops:
            if o[0] == "1q": p[o[2]] = tr(o[1], back) @ p[o[2]]
            else:
                j = (tr(o[1], back) @ np.outer(p[o[2]], p[o[3]]).ravel()).reshape(4, 4); p[o[2]], p[o[3]] = j.sum(1), j.sum(0)
    p = np.zeros((n, 4)); p[:, 0] = 1; p[C["qm"]] = (0, 0, 0, 1); wM = []
    for t in range(L): wM.append(p[:, 1] + p[:, 2]); step(p, C["moments"][t], False)
    p = np.zeros((n, 4)); p[:, 0] = 1
    for q in C["bf"]: p[q] = (0, 1, 0, 0)
    wB = [None] * (L + 1); wB[L] = p[:, 1] + p[:, 2]
    for t in reversed(range(L)): step(p, C["moments"][t], True); wB[t] = p[:, 1] + p[:, 2]
    return wM, wB

def geo_cones(C, trace, at):
    """worldline cones: lo[t] = reached forward from qm through moments 0..t-1, hi[t] = reached backward from bf through L-1..t"""
    L = len(C["moments"]); S = {C["qm"]}; lo = []
    for t in range(L):
        lo.append(set(S))
        for o, w in zip(C["moments"][t], trace[t]):
            if o[0] == "2q" and (w[0] in S or w[1] in S): S |= set(w)
    S = {at["L"][q] for q in C["bf"]}; hi = [None] * (L + 1); hi[L] = set(S)
    for t in reversed(range(L)):
        for o, w in zip(C["moments"][t], trace[t]):
            if o[0] == "2q" and (w[0] in S or w[1] in S): S |= set(w)
        hi[t] = set(S)
    return lo, hi

def flip_probs(C, T, mode="mf"):
    """cut gate (moment, op) -> (pX, pZ, outside measurement cone, outside butterfly cone). The gate swaps: the worldline that
    enters on the first listed qubit leaves on the second."""
    wM, wB = weights(C); lo, hi = geo_cones(C, T.trace, T.at); P = {}
    for mi, (m, row) in enumerate(zip(C["moments"], T.trace)):
        for oi, (o, w) in enumerate(zip(m, row)):
            if o[0] != "2q" or (w[0] in T.ix) == (w[1] in T.ix): continue
            first = w[0] not in T.ix; b = w[0] if first else w[1]; qb, qa = (o[2], o[3]) if first else (o[3], o[2])
            pX, pZ = float(wB[mi + 1][qa]), float(wM[mi][qb])
            assert (pX == 0 or b in hi[mi + 1]) and (pZ == 0 or b in lo[mi]), "weight outside the geometric cone"
            if mode == "bin": pX, pZ = 0.5 * (b in hi[mi + 1]), 0.5 * (b in lo[mi])
            P[(mi, oi)] = (pX, pZ, not (w[0] in lo[mi] or w[1] in lo[mi]), not (w[0] in hi[mi + 1] or w[1] in hi[mi + 1]))
    return P

def sign_sets(C, P, seed, lam=1.0, links="xz", force=None):
    """-> four gate-indexed sign dicts (forward 1, backward 1, forward 2, backward 2) and the number of flips drawn.
    force = "M" / "B": flips with probability 1/2 on the cut gates outside the measurement / butterfly cone only (gate GF3)"""
    g2 = [(mi, oi) for mi, m in enumerate(C["moments"]) for oi, o in enumerate(m) if o[0] == "2q"]
    s = np.random.default_rng(seed).choice((-1, 1), len(g2))          # base signs: the same draw as wl21.Trunc(gsign=True)
    if os.environ.get("NEG", "0") == "1": s = -s                      # antithetic partner: every base sign negated
    u = np.random.default_rng([seed, 21]).random((len(g2), 3)); out = [dict() for _ in range(4)]; nf = 0
    for i, g in enumerate(g2):
        pX, pZ, outM, outB = P.get(g, (0.0, 0.0, False, False))
        if force == "M": pX, pZ = (0.5, 0.0) if outM else (0.0, 0.0)
        elif force == "B": pX, pZ = (0.0, 0.5) if outB else (0.0, 0.0)
        else: pX, pZ = lam * pX * ("x" in links), lam * pZ * ("z" in links)
        e = [-1 if u[i, 0] < pX else 1, -1 if u[i, 1] < pZ else 1, -1 if u[i, 2] < pX else 1]
        if "c" in links: e[2] = e[0]                                # the same butterfly flip in both echoes
        nf += e.count(-1)
        f1 = int(s[i]); b1 = f1 * e[0]; f2 = b1 * e[1]; b2 = f2 * e[2]
        for d, v in zip(out, (f1, b1, f2, b2)): d[g] = v
    return out, nf

def with_signs(T0, gs):
    T = copy.copy(T0); T.gs = gs; T.cut, T.J, T.s = 0, [], []
    T.lo = T.ops(0, T.C["d"]); T.hi = T.ops(T.C["d"], len(T.C["moments"])); return T

def c4_flip(sim, TT, P1=None, P2=None):
    """as wl21.c4_wl with one truncated circuit per traversal: TT = (forward 1, backward 1, forward 2, backward 2)"""
    cp = sim.cp; W = TT[0].W; v = cp.zeros(1 << W, sim.dt); v[0] = 1
    for half, P in ((0, P1), (1, P2)):
        TF, TB = TT[2 * half], TT[2 * half + 1]; pb = TF.pauli_bits(P)
        if half: sim.ap(v, W, ("1q", PZ, TF.zbit))
        sim.run_ops(v, W, TF.lo, False)
        for i, p in pb: sim.ap(v, W, ("1q", (PX, PY, PZ)[p - 1], i))
        sim.run_ops(v, W, TF.hi, False)
        for i in TF.xbits: sim.ap(v, W, ("1q", PX, i))
        sim.run_ops(v, W, TB.hi, True)
        for i, p in pb: sim.ap(v, W, ("1q", (PX, PY, PZ)[p - 1], i))
        sim.run_ops(v, W, TB.lo, True)
    out = cp.zeros(1, np.float64); sim.kz((1024,), (256,), (v, np.int64(1 << W), np.int32(TT[0].zbit), out))
    val = float(out.get()[0]); del v; cp.get_default_memory_pool().free_all_blocks(); return val

def c4_ref(MM, P1=None, P2=None):
    """dense qubit-space reference: google_circ.c4_exact with one n-qubit modified circuit per traversal (dropped worldlines
    simulated along; their part is the same in every traversal and cancels in each echo)"""
    C = MM[0]; n, qm, d, L = C["n"], C["qm"], C["d"], len(C["moments"]); v = np.zeros(1 << n, complex); v[0] = 1
    for half, P in ((0, P1), (1, P2)):
        F, B = MM[2 * half], MM[2 * half + 1]
        if half: ap1(v, PZ, qm, n)
        apply_moments(v, F, 0, d, False)
        if P is not None: pauli_string(v, P, n)
        apply_moments(v, F, d, L, False)
        for q in C["bf"]: ap1(v, PX, q, n)
        apply_moments(v, B, d, L, True)
        if P is not None: pauli_string(v, P, n)
        apply_moments(v, B, 0, d, True)
    zs = 1 - 2 * ((np.arange(1 << n) >> qm) & 1); return float(np.vdot(v, zs * v).real)

def stats(P):
    a = np.array([v[:2] for v in P.values()]) if P else np.zeros((0, 2)); oM = sum(v[2] for v in P.values()); oB = sum(v[3] for v in P.values())
    return dict(cut=len(P), nX=int((a[:, 0] > 0).sum()), sumX=float(a[:, 0].sum()), nZ=int((a[:, 1] > 0).sum()), sumZ=float(a[:, 1].sum()),
                outM=int(oM), outB=int(oB))

if __name__ == "__main__":
    mode = sys.argv[1]; out = os.environ.get("OUT", "."); NP = int(os.environ.get("NP", 4)); t0 = time.time()
    flip = os.environ.get("FLIP", "mf"); lam = float(os.environ.get("LAM", 1.0)); links = os.environ.get("LINKS", "xz")
    from wl21 import Trunc, c4_wl
    if mode == "info":
        n, W = int(sys.argv[2]), int(sys.argv[3]); C = load(n, 0); T0 = Trunc(C, W, 0, gsign=True)
        for fm in ("mf", "bin"):
            st = stats(flip_probs(C, T0, fm))
            print(f"{n}q W {W} {fm}: cut {st['cut']}; butterfly flips possible on {st['nX']} (sum pX {st['sumX']:.1f}), measurement flips on "
                  f"{st['nZ']} (sum pZ {st['sumZ']:.1f}); cut gates outside the measurement cone {st['outM']}, outside the butterfly cone {st['outB']}")
        sys.exit(0)
    from trunc21 import GPUSim, pauli_pairs
    if mode == "gate":
        n, k, W = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); C = load(n, k); seed = int(os.environ.get("SEED", 5))
        T0 = Trunc(C, W, 0, gsign=True); P = flip_probs(C, T0, flip); print(f"   {n}q k {k} W {W} {flip}: {stats(P)}", flush=True)
        br = [(None, None)] + pauli_pairs(n, k, 1); sims = {dt: GPUSim(os.environ.get("GPU", "0"), dt) for dt in ("c128", "c64")}
        # GF1: no flips = rule D with gate-indexed signs
        TT = [with_signs(T0, g) for g in sign_sets(C, P, seed, 0.0)[0]]; TD = Trunc(C, W, seed, gsign=True)
        for b, (P1, P2) in enumerate(br):
            x, y = c4_flip(sims["c128"], TT, P1, P2), c4_wl(sims["c128"], TD, P1, P2)
            print(f"GF1 {n}q k {k} W {W} br {b}: no flips {x:+.12f}  rule D {y:+.12f}  |diff| {abs(x - y):.2e}", flush=True)
        base = [c4_flip(sims["c128"], TT, P1, P2) for P1, P2 in br]
        # GF2: flips drawn, GPU worldline space vs dense qubit space
        sets, nf = sign_sets(C, P, seed, lam, links); TT = [with_signs(T0, g) for g in sets]; MM = [t.modified_circuit() for t in TT]
        for b, (P1, P2) in enumerate(br):
            ref = c4_ref(MM, P1, P2)
            for dt in ("c128", "c64"):
                x = c4_flip(sims[dt], TT, P1, P2)
                print(f"GF2 {n}q k {k} W {W} ({nf} flips) br {b} {dt}: GPU {x:+.12f}  dense reference {ref:+.12f}  |diff| {abs(x - ref):.2e}"
                      f"   (no flips {base[b]:+.6f})", flush=True)
        # GF3: flips forced where they must not matter
        for f in ("M", "B"):
            sets, nf = sign_sets(C, P, seed, force=f); TT = [with_signs(T0, g) for g in sets]
            for b, (P1, P2) in enumerate(br):
                x = c4_flip(sims["c128"], TT, P1, P2)
                print(f"GF3 {n}q k {k} W {W} forced outside the {'measurement' if f == 'M' else 'butterfly'} cone ({nf} flips) br {b}: "
                      f"{x:+.12f}  no flips {base[b]:+.12f}  |diff| {abs(x - base[b]):.2e}", flush=True)
        print(f"@@GATE_DONE@@ {time.time() - t0:.0f} s", flush=True); sys.exit(0)
    n, W, k0, k1 = (int(x) for x in sys.argv[2:6]); sim = GPUSim(os.environ.get("GPU", "0"), os.environ.get("DT", "c64"))
    S = int(os.environ.get("SIGNS", 8)); S0 = int(os.environ.get("SEED0", 1000))
    KEPT = sorted(int(x) for x in os.environ["KEPT"].split(",")) if os.environ.get("KEPT") else None
    assert KEPT is None or len(set(KEPT)) == len(KEPT) == W, ("KEPT must hold W distinct worldlines", KEPT, W)
    setting = dict(n=n, W=W, NP=NP, dt=os.environ.get("DT", "c64"), rule=f"F{S}", flip=flip, lam=lam, links=links, S=S, seed0=S0,
                   neg=int(os.environ.get("NEG", "0")), kept_req=",".join(map(str, KEPT)) if KEPT else "residence")
    have = set()
    if os.path.exists(os.path.join(out, "vals.jsonl")):
        for l in open(os.path.join(out, "vals.jsonl")):
            r = json.loads(l)
            bad = [f"{f}: file {r.get(f)!r}, this run {v!r}" for f, v in setting.items() if r.get(f) != v]
            if bad: print(f"@@SETTINGS_MISMATCH@@ {out}/vals.jsonl holds circuit {r['k']} with other settings ({'; '.join(bad)})", flush=True); sys.exit(3)
            if r["k"] in have: print(f"@@DUPLICATE_RECORD@@ {out}/vals.jsonl holds circuit {r['k']} twice", flush=True); sys.exit(3)
            have.add(r["k"])
    for k in range(k0, k1):
        if k in have: print(f"circuit {k}: already in {out}/vals.jsonl, skipped", flush=True); continue
        t1 = time.time(); C = load(n, k); T0 = Trunc(C, W, 0, K=KEPT, gsign=True); P = flip_probs(C, T0, flip); pp = pauli_pairs(n, k, NP); per = []; nfs = []
        for seed in range(S0, S0 + S):
            sets, nf = sign_sets(C, P, seed, lam, links); TT = [with_signs(T0, g) for g in sets]; sim.cache.clear(); nfs.append(nf)
            per.append([c4_flip(sim, TT)] + [c4_flip(sim, TT, P1, P2) for P1, P2 in pp])
        per = np.array(per); vals = per.mean(0).tolist(); offs = (per[:, 0] - per[:, 1:].mean(1)).tolist()
        rec = dict(k=k, **setting,
                   removed=T0.cut, kept=T0.W, kept_set=T0.K, c4=vals, off=vals[0] - float(np.mean(vals[1:])), off2=vals[0] - float(np.mean(vals[1:3])),
                   off_per_sample=offs, flips=nfs, sec=round(time.time() - t1, 1), **stats(P))
        with open(os.path.join(out, "vals.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{n}q W {W} k {k} rule F {flip} lam {lam} {links}: cut {T0.cut}, flips/sample {np.mean(nfs):.1f}, off {rec['off']:+.6f}, {rec['sec']} s", flush=True)
    print(f"@@DONE@@ {n} {W} {k0} {k1} {time.time() - t0:.0f} s", flush=True)
