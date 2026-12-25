#!/usr/bin/env python3
"""Worldline truncation: rules B, C and D, and the first-order cluster runs (CCE). Rule D is the truncation of PathTube-Worldline; the
class Trunc (the truncated circuit) and c4_wl (its value on one GPU) are used by every other file of rc/trunc and by rc/waist.

Every two-qubit gate of these circuits is SWAP x diagonal (theta = pi/2; swap_diag asserts it for every gate it meets):
G = SWAP . diag(D), D[x_a, x_b] = exp(i theta(x_a, x_b)). The SWAP only moves a worldline from one qubit to the other; the
entangling content is the ZZ term of theta = c + h_a z_a + h_b z_b + J0 z_a z_b (z = 1 - 2x). J0 = J + m pi/2 with J in
[-pi/4, pi/4]; exp(i m pi/2 z_a z_b) = (i z_a z_b)^m is local, so it goes into the local part (Z_a Z_b for odd m).
A worldline is labelled by the qubit it starts on.

Rule B at W worldlines: keep the W worldlines of largest residence (moments inside the measurement cone grown forward through U_lo from
the worldline of qm, plus inside the butterfly cone grown backward through U_hi from the worldlines on bf at the end). Every gate keeps
its SWAP and its local phases; the J term is dropped where a kept worldline meets a dropped one (a cut gate). The dropped worldlines
then never couple to the kept ones, and in the echo their part returns to |0> exactly (U_lo,d P_d U_hi,d U_hi,d^dag P_d U_lo,d^dag = 1:
no butterfly on them, P^2 = 1), so the kept part is simulated alone on 2^W amplitudes with worldlines as indices.
Rule C (SEL=cut): rule B on a kept set with few cut gates (mincut) instead of the largest residence.
Rule D (SIGNS=S): every cut gate also gets the field exp(i J s z_k) on its kept worldline k, with a random sign s = +-1 that is the same in
every copy of U and U^dag: the dropped worldline acts as a frozen classical field. The value is the mean over S sign samples.
Rule A (trunc21.py) deletes the whole gate instead, which also stops the worldline from moving.

modes:  gate n k W              GPU c128/c64 worldline simulation vs google_circ.c4_exact on the n-qubit circuit whose cut gates
                                carry D exp(-i J z_a z_b) (independent route: qubit space, dropped worldlines simulated along);
                                W = n is the original circuit
        run  n W k0 k1          circuits k0..k1-1: one JSON line per circuit appended to OUT/vals.jsonl (rule, kept_set, removed = number
                                of cut gates, c4 per branch, off, off_per_sample); a rerun appends again, it does not skip
        info n W                kept worldlines, cut gates, |J| range
env: GZIP or GCACHE (circuits, see units/google_circ.py), GPU, DT c64 | c128, NP (Pauli pairs, default 4), OUT,
     SIGNS (sign samples; 0, the default, is rule B or C), SEED0 (default 1000: the samples use seeds SEED0 .. SEED0 + SIGNS - 1, the same for
     every circuit), SEL res | cut, GSIGN=1 (signs indexed by gate; recorded as gsign),
     KEPT (run mode: comma-separated kept worldlines, len = W, default largest residence; recorded as kept_set),
     CCE=1 (with SIGNS: rule D plus the first-order worldline cluster terms, rule "D-CCE1"), CCE=2 (also the pair terms),
     CCEJ (with CCE: comma-separated dropped worldlines to toggle, default all dropped; recorded as dropped, all_dropped),
     gate only: SEED, KADD (all | comma list of worldlines added to the kept set)"""
import os, sys, json, time, numpy as np
from google_circ import load, c4_exact, PX, PY, PZ
from trunc21 import GPUSim, pauli_pairs

PERM = (0, 2, 1, 3); Z = np.array([1.0, -1.0])

def swap_diag(G):
    D = np.array([G[PERM[j], j] for j in range(4)]); R = np.array(G, complex)
    for j in range(4): R[PERM[j], j] = 0
    assert np.max(np.abs(R)) < 1e-12, "two-qubit gate is not SWAP x diagonal"
    return D.reshape(2, 2)                                            # D2[x_a, x_b], x_a = bit of qubit o[2] before the gate

def split_D(G):
    """-> local diagonals la, lb (length 2), residual J in [-pi/4, pi/4], constant phase: D = ph * outer(la, lb) * exp(i J zz)"""
    D = swap_diag(G); th = np.angle(D)
    c = th.sum() / 4; ha = (th[0, 0] + th[0, 1] - th[1, 0] - th[1, 1]) / 4; hb = (th[0, 0] - th[0, 1] + th[1, 0] - th[1, 1]) / 4
    J = (th[0, 0] - th[0, 1] - th[1, 0] + th[1, 1]) / 4; m = int(np.round(J / (np.pi / 2))); J -= m * np.pi / 2
    la, lb = np.exp(1j * ha * Z), np.exp(1j * hb * Z)
    if m % 2: la, lb = la * Z, lb * Z
    ph = np.exp(1j * c) * 1j ** m
    assert np.allclose(D, ph * np.outer(la, lb) * np.exp(1j * J * np.outer(Z, Z)), atol=1e-12), "D split does not reconstruct"
    return la, lb, J, ph

def worldlines(C):
    """forward pass: per moment and op the worldlines on its qubits (time-0 label = qubit); positions before moment d and at L"""
    pos = list(range(C["n"])); trace = []; at = {}
    for mi, m in enumerate(C["moments"]):
        if mi == C["d"]: at["d"] = pos[:]
        row = []
        for o in m:
            if o[0] == "1q": row.append((pos[o[2]],))
            else:
                wa, wb = pos[o[2]], pos[o[3]]; row.append((wa, wb)); pos[o[2]], pos[o[3]] = wb, wa
        trace.append(row)
    at["L"] = pos[:]; return trace, at

def residence_wl(C, trace, at):
    d, L = C["d"], len(C["moments"]); res = np.zeros(C["n"]); S = {C["qm"]}
    for t in range(d):
        for o, w in zip(C["moments"][t], trace[t]):
            if o[0] == "2q" and (w[0] in S or w[1] in S): S |= set(w)
        for x in S: res[x] += 1
    S = {at["L"][q] for q in C["bf"]}
    for t in reversed(range(d, L)):
        for o, w in zip(C["moments"][t], trace[t]):
            if o[0] == "2q" and (w[0] in S or w[1] in S): S |= set(w)
        for x in S: res[x] += 1
    return res

def worldline_links(C, trace):
    """A[w1, w2] = number of two-qubit gates between worldlines w1 and w2"""
    n = C["n"]; A = np.zeros((n, n))
    for m, row in zip(C["moments"], trace):
        for o, w in zip(m, row):
            if o[0] == "2q": A[w[0], w[1]] += 1; A[w[1], w[0]] += 1
    return A

def mincut(A, must, K0, restarts=16, seed=0):
    """kept set of size |K0| containing must with the fewest links to the rest: steepest single swaps from K0 and from random
    starts; swap gain (i out, j in) = (s_in - s_out)[i] + (s_out - s_in)[j] + 2 A[i, j]"""
    n = len(A); rng = np.random.default_rng(seed); free = np.array([w for w in range(n) if w not in must]); best = (np.inf, None)
    for r in range(restarts):
        inK = np.zeros(n, bool); inK[list(must)] = True
        if r == 0: inK[list(K0)] = True
        else: inK[rng.choice(free, len(K0) - len(must), replace=False)] = True
        while True:
            s_in = A[:, inK].sum(1); s_out = A[:, ~inK].sum(1); Ki = free[inK[free]]; Oi = np.where(~inK)[0]
            D = (s_in - s_out)[Ki][:, None] + (s_out - s_in)[Oi][None, :] + 2 * A[np.ix_(Ki, Oi)]
            a, b = np.unravel_index(np.argmin(D), D.shape)
            if D[a, b] >= 0: break
            inK[Ki[a]] = False; inK[Oi[b]] = True
        cut = A[np.ix_(inK, ~inK)].sum()
        if cut < best[0]: best = (cut, sorted(np.where(inK)[0].tolist()))
    return best[1]

class Trunc:
    """rule B applied to circuit C at W worldlines: fused worldline-space ops of U_lo, U_hi, Pauli map, butterfly and Z bits.
    SEL=res (default): kept = largest residence; SEL=cut: kept = mincut() started from the residence set (rule C).
    seed given (rule D): every cut link also gets exp(i J s z_k) on its kept worldline k, s = +-1 drawn in link order from
    default_rng(seed), the same in every copy of U and U^dag: the dropped worldline acts as a classical field frozen during the gate"""
    def __init__(self, C, W, seed=None, K=None, gsign=False):
        self.C = C; trace, at = worldlines(C); res = residence_wl(C, trace, at); n = C["n"]
        must = {C["qm"]} | {at["L"][q] for q in C["bf"]}; self.res = res
        order = sorted(range(n), key=lambda w: (w not in must, -res[w], w)); self.K = sorted(order[:min(W, n)])
        if os.environ.get("SEL", "res") == "cut" and W < n: self.K = mincut(worldline_links(C, trace), must, self.K)
        if K is not None: assert must <= set(K), "explicit kept set must contain qm and bf worldlines"; self.K = sorted(set(K))
        self.ix = {w: i for i, w in enumerate(self.K)}; self.W = len(self.K); self.trace, self.at = trace, at
        self.cut, self.J, self.s = 0, [], []; self.rng = None if seed is None else np.random.default_rng(seed)
        self.gs = None                                                # gsign: s indexed by gate (moment, op), not by draw order,
        if seed is not None and gsign:                                # so a link keeps its sign when the kept set changes (CCE)
            g2 = [(mi, oi) for mi, m in enumerate(C["moments"]) for oi, o in enumerate(m) if o[0] == "2q"]
            self.gs = dict(zip(g2, self.rng.choice((-1, 1), len(g2)).tolist()))
        self.lo = self.ops(0, C["d"]); self.hi = self.ops(C["d"], len(C["moments"]))
        self.xbits = [self.ix[at["L"][q]] for q in C["bf"]]; self.zbit = self.ix[C["qm"]]
    def ops(self, lo, hi):
        ix, I = self.ix, np.eye(2); pend = {}; out = []
        for mi in range(lo, hi):
            for oi, (o, w) in enumerate(zip(self.C["moments"][mi], self.trace[mi])):
                if o[0] == "1q":
                    if w[0] in ix: i = ix[w[0]]; pend[i] = o[1] @ pend[i] if i in pend else o[1]
                    continue
                ka, kb = w[0] in ix, w[1] in ix
                if ka and kb:
                    a, b = ix[w[0]], ix[w[1]]
                    out.append(("2q", np.diag(swap_diag(o[1]).ravel()) @ np.kron(pend.pop(a, I), pend.pop(b, I)), a, b))
                elif ka or kb:
                    la, lb, J, _ = split_D(o[1]); self.cut += 1; self.J.append(J)
                    i, l = (ix[w[0]], la) if ka else (ix[w[1]], lb)
                    s = 0 if self.rng is None else (self.gs[(mi, oi)] if self.gs else int(self.rng.choice((-1, 1))))
                    self.s.append(s); l = l * np.exp(1j * J * s * Z)
                    pend[i] = np.diag(l) @ pend[i] if i in pend else np.diag(l)
        return out + [("1q", G, q) for q, G in sorted(pend.items())]
    def pauli_bits(self, P):
        """Pauli string on qubits at time d -> [(bit, p)] on kept worldlines (dropped ones cancel in the echo)"""
        if P is None: return []
        return [(self.ix[self.at["d"][q]], int(p)) for q, p in enumerate(P) if p and self.at["d"][q] in self.ix]
    def modified_circuit(self):
        """n-qubit circuit with D -> D exp(-i J z_a z_b) exp(i J s z_kept) on the cut gates (the reference route for the gate)"""
        mom = []; c = 0
        for m, row in zip(self.C["moments"], self.trace):
            ops = []
            for o, w in zip(m, row):
                if o[0] == "2q" and ((w[0] in self.ix) != (w[1] in self.ix)):
                    D = swap_diag(o[1]); J = split_D(o[1])[2]; s = self.s[c]; c += 1
                    f = np.exp(1j * J * s * Z)[:, None] if w[0] in self.ix else np.exp(1j * J * s * Z)[None, :]
                    Dn = (D * np.exp(-1j * J * np.outer(Z, Z)) * f).ravel()
                    G = np.zeros((4, 4), complex)
                    for j in range(4): G[PERM[j], j] = Dn[j]
                    ops.append(("2q", G, o[2], o[3]))
                else: ops.append(o)
            mom.append(ops)
        T = dict(self.C); T["moments"] = mom; return T

def c4_wl(sim, T, P1=None, P2=None):
    cp = sim.cp; W = T.W; v = cp.zeros(1 << W, sim.dt); v[0] = 1
    def paulis(pb):
        for i, p in pb: sim.ap(v, W, ("1q", (PX, PY, PZ)[p - 1], i))
    for half, P in ((0, P1), (1, P2)):
        if half: sim.ap(v, W, ("1q", PZ, T.zbit))
        pb = T.pauli_bits(P)
        sim.run_ops(v, W, T.lo, False); paulis(pb); sim.run_ops(v, W, T.hi, False)
        for i in T.xbits: sim.ap(v, W, ("1q", PX, i))
        sim.run_ops(v, W, T.hi, True); paulis(pb); sim.run_ops(v, W, T.lo, True)
    out = cp.zeros(1, np.float64); sim.kz((1024,), (256,), (v, np.int64(1 << W), np.int32(T.zbit), out))
    val = float(out.get()[0]); del v; cp.get_default_memory_pool().free_all_blocks(); return val

if __name__ == "__main__":
    mode = sys.argv[1]; out = os.environ.get("OUT", "."); NP = int(os.environ.get("NP", 4)); t0 = time.time()
    if mode == "info":
        n, W = int(sys.argv[2]), int(sys.argv[3]); T = Trunc(load(n, 0), W); J = np.abs(T.J) if T.J else np.zeros(1)
        print(f"{n}q W {W} rule B: kept {T.W} worldlines, cut links {T.cut} of {sum(o[0] == '2q' for m in T.C['moments'] for o in m)}, "
              f"|J| {J.min():.3f}-{J.max():.3f}; kept {T.K}"); sys.exit(0)
    if mode == "gate":
        n, k, W = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); C = load(n, k); sd = os.environ.get("SEED")
        sd = None if sd is None else int(sd); gs = os.environ.get("GSIGN", "0") == "1"; T = Trunc(C, W, sd, gsign=gs)
        add = os.environ.get("KADD", "")                              # KADD = all | comma list: worldlines added to the kept set
        if add: T = Trunc(C, W, sd, K=list(range(n)) if add == "all" else T.K + [int(x) for x in add.split(",")], gsign=gs)
        M = T.modified_circuit(); print(f"   kept {T.W}, cut {T.cut}, signs {T.s}", flush=True)
        for br, (P1, P2) in enumerate([(None, None)] + pauli_pairs(n, k, 1)):
            ref = c4_exact(M, P1, P2)
            for dt in ("c128", "c64"):
                g = c4_wl(GPUSim(os.environ.get("GPU", "0"), dt), T, P1, P2)
                print(f"GB {n}q k {k} W {W} (cut {T.cut}) br {br} {dt}: GPU {g:+.12f}  c4_exact(modified) {ref:+.12f}  |diff| {abs(g - ref):.2e}", flush=True)
        if T.W >= n: print(f"   original circuit c4_exact br 0 {c4_exact(C):+.12f}", flush=True)
        print(f"@@GATE_DONE@@ {time.time() - t0:.0f} s", flush=True); sys.exit(0)
    n, W, k0, k1 = (int(x) for x in sys.argv[2:6]); sim = GPUSim(os.environ.get("GPU", "0"), os.environ.get("DT", "c64"))
    S = int(os.environ.get("SIGNS", 0)); S0 = int(os.environ.get("SEED0", 1000))   # rule D: S sign samples, seeds S0..S0+S-1, same for every circuit
    rule = "D" if S else ("B" if os.environ.get("SEL", "res") == "res" else "C"); gs = os.environ.get("GSIGN", "0") == "1"
    cce = int(os.environ.get("CCE", "0"))
    assert all(os.environ.get(v, "x").strip() for v in ("KEPT", "CCEJ")), "KEPT or CCEJ is set but empty (unset it for the default)"
    KEPT = sorted(int(x) for x in os.environ["KEPT"].split(",")) if "KEPT" in os.environ else None
    CCEJ = {int(x) for x in os.environ["CCEJ"].split(",")} if "CCEJ" in os.environ else None
    assert KEPT is None or (len(set(KEPT)) == len(KEPT) == W and all(0 <= w < n for w in KEPT)), ("KEPT must hold W distinct worldlines below n", KEPT, W)
    if cce >= 1:
        # first-order worldline cluster correction: for every sign sample, F0 = rule D on the kept set K, F_j = rule D on K + {j}
        # for each dropped worldline j (signs indexed by gate, so F_j - F0 changes only the links of j); stored raw per sample
        # (frontier.cluster_correction works from these), with the additive sum F0 + sum_j (F_j - F0) as off_add
        # CCE=2 adds the pair terms F_jk (rule D on K + {j, k}) for every pair of dropped worldlines; the second-order linked-cluster
        # sum adds sum_{j<k} mean_s [offjk - offj - offk + off0]
        assert S > 0; rule = f"D-CCE{cce}"
        for k in range(k0, k1):
            t1 = time.time(); C = load(n, k); pp = pauli_pairs(n, k, NP); F0, FJ, FJK = [], [], []
            for seed in range(S0, S0 + S):
                T = Trunc(C, W, seed, K=KEPT, gsign=True); sim.cache.clear(); alld = sorted(set(range(n)) - set(T.K), key=lambda w: (-T.res[w], w))
                assert CCEJ is None or CCEJ <= set(alld), ("CCEJ must list dropped worldlines", sorted(CCEJ - set(alld))); drop = [j for j in alld if CCEJ is None or j in CCEJ]
                v = [c4_wl(sim, T)] + [c4_wl(sim, T, P1, P2) for P1, P2 in pp]; F0.append(v); row = []; cuts = []
                for j in drop:
                    Tj = Trunc(C, W, seed, K=T.K + [j], gsign=True); sim.cache.clear(); cuts.append(Tj.cut)
                    row.append([c4_wl(sim, Tj)] + [c4_wl(sim, Tj, P1, P2) for P1, P2 in pp])
                FJ.append(row); prs = [(a, b) for a in range(len(drop)) for b in range(a + 1, len(drop))] if cce >= 2 else []; prow = []
                for a, b in prs:
                    Tjk = Trunc(C, W, seed, K=T.K + [drop[a], drop[b]], gsign=True); sim.cache.clear()
                    prow.append([c4_wl(sim, Tjk)] + [c4_wl(sim, Tjk, P1, P2) for P1, P2 in pp])
                FJK.append(prow)
            F0, FJ = np.array(F0), np.array(FJ)                       # F0[s, branch], FJ[s, j, branch]
            o0 = F0[:, 0] - F0[:, 1:].mean(1); oj = FJ[:, :, 0] - FJ[:, :, 1:].mean(2)
            add = float(o0.mean() + (oj - o0[:, None]).mean(0).sum()); x2 = {}
            if cce >= 2:
                FJK = np.array(FJK); ojk = FJK[:, :, 0] - FJK[:, :, 1:].mean(2); ia, ib = np.array(prs).T
                d2 = ojk - oj[:, ia] - oj[:, ib] + o0[:, None]
                x2 = dict(pairs=prs, offjk_per_sample=ojk.tolist(), off_add2=add + float(d2.mean(0).sum()))
            rec = dict(n=n, W=W, k=k, NP=NP, dt=os.environ.get("DT", "c64"), rule=rule, S=S, seed0=S0, gsign=True, removed=T.cut, kept=T.W, kept_set=T.K,
                       dropped=drop, all_dropped=alld, cut_j=cuts, off=float(o0.mean()), off_add=add, off0_per_sample=o0.tolist(),
                       offj_per_sample=oj.tolist(), c4_0=F0.mean(0).tolist(), sec=round(time.time() - t1, 1), **x2)
            with open(os.path.join(out, "vals.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
            print(f"{n}q W {W} k {k} {rule}: cut {T.cut}, {len(drop)} dropped, off D {rec['off']:+.6f}, add {add:+.6f}"
                  + (f", add2 {x2['off_add2']:+.6f}" if x2 else "") + f", {rec['sec']} s", flush=True)
        print(f"@@DONE@@ {n} {W} {k0} {k1} {time.time() - t0:.0f} s", flush=True); sys.exit(0)
    for k in range(k0, k1):
        t1 = time.time(); C = load(n, k); per = []
        for seed in (range(S0, S0 + S) if S else [None]):
            T = Trunc(C, W, seed, K=KEPT, gsign=gs); sim.cache.clear()
            per.append([c4_wl(sim, T)] + [c4_wl(sim, T, P1, P2) for P1, P2 in pauli_pairs(n, k, NP)])
        per = np.array(per); vals = per.mean(0).tolist(); offs = (per[:, 0] - per[:, 1:].mean(1)).tolist()
        rec = dict(n=n, W=W, k=k, NP=NP, dt=os.environ.get("DT", "c64"), rule=rule, S=S, seed0=S0 if S else None, gsign=gs, removed=T.cut, kept=T.W, kept_set=T.K, c4=vals,
                   off=vals[0] - float(np.mean(vals[1:])), off2=vals[0] - float(np.mean(vals[1:3])), off_per_sample=offs if S else None,
                   sec=round(time.time() - t1, 1))
        with open(os.path.join(out, "vals.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{n}q W {W} k {k} rule {rule}: cut {T.cut}, off {rec['off']:+.6f} (2 pairs {rec['off2']:+.6f}), {rec['sec']} s", flush=True)
    print(f"@@DONE@@ {n} {W} {k0} {k1} {time.time() - t0:.0f} s", flush=True)
