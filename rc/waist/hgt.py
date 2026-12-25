#!/usr/bin/env python3
"""Generalized cut for the waist engine: a staircase-shaped cut surface and diagonal labels, for circuits in the worldline frame (every
two-qubit gate diagonal, trunc/wlc21.py). It chooses how the kept circuit is split into two dense blocks and builds their operators.

hg_block.py cuts the circuit at the insertion moment d and takes as dense blocks every qubit touched
by each half. Here the cut is a causally consistent surface: worldline w has its gates at moments < tau[w] on the lo side and the
rest on the hi side, and no two-qubit gate straddles the surface. With A_e = lo-side circuit (Pauli string P_e inserted before
moment d on the worldlines with tau > d) and V_e = hi-side circuit (P_e inserted on the worldlines with tau <= d),
    U with P_e = V_e A_e,   B_e = V_e^dag X V_e,   M_ee' = A_e Z A_e'^dag,   phi_e = A_e |0>,
    w1 = B_1 phi_1,  w2 = M_21 w1,  w3 = B_2 w2,  C4 = <w3| M_22 |w3>        (the same chain as hg_block when tau = d everywhere).
Dense sets: DM = worldlines with a lo-side gate (M and phi live there). B needs only the hi-side gates inside the backward light
cone of the butterfly; a cone worldline is dense for B when a non-diagonal single-qubit gate (or a hi-side Pauli) on it lies inside
the cone, otherwise B is diagonal in its z and it is a label: its two-qubit gates become single-qubit diagonals on the partner,
fixed by the label bit. Labels in DM are part of the a index (B is block diagonal over a anyway); a label outside DM sits in |0>.
Layout as hg_block: W[c, a, mid], Lo = mid + a (DM), Hi = mid + c (dense for B).

plan(Cw, t): tau from a flat cut at the even moment t: (1) K = cone of the measured worldline through moments < t - 1, tau = t on K
and 0 elsewhere; (2) a gate of the last two-qubit layer t - 1 between K and a worldline outside goes to the hi side (tau = t - 1 on
its K end); an earlier straddling gate pulls its other end to the lo side (closure); (3) a worldline of DM whose only dense hi-side
gate inside the butterfly cone is its single-qubit gate at moment t gets tau = t + 1, which makes it a label for B.
Any consistent tau gives the same C4 (gate W1, hgt_test.py, against the dense circuit); the plan only decides the block sizes.

classes: Cut (structure and op lists), Dense (numpy reference chain, small n), GenOps (mixin with the generalized operators, used by the
generated engines hgt_gpu.py and hgt_dist.py), BigBlock (mixin with chunked device routines, used by hgt_dist.py). Environment: HGT_CH
(chunk size of BigBlock, in entries)."""
import os, numpy as np
from google_circ import PX, PY, PZ, ap1, ap2
PAULI = (None, PX, PY, PZ)

def _isdiag(G): return bool(np.abs(G - np.diag(np.diag(G))).max() < 1e-12)

def flat_tau(Cw, t): return {w: t for w in range(Cw["n"])}

def consistent(Cw, tau):
    return all((mi < tau[o[2]]) == (mi < tau[o[3]]) for mi, m in enumerate(Cw["moments"]) for o in m if o[0] == "2q")

def plan(Cw, t, labels=True):
    n, M = Cw["n"], Cw["moments"]; assert t % 2 == 0 and all(_isdiag(o[1]) for m in M for o in m if o[0] == "2q")
    K = {Cw["qm"]}
    for m in M[:t - 1]:
        for o in m:
            if o[0] == "2q" and (o[2] in K or o[3] in K): K |= {o[2], o[3]}
    tau = {w: (t if w in K else 0) for w in range(n)}
    for _ in range(4 * n):
        ch = False
        for mi, m in enumerate(M[:t]):
            for o in m:
                if o[0] != "2q": continue
                for u, x in ((o[2], o[3]), (o[3], o[2])):
                    if mi < tau[u] and mi >= tau[x]:
                        if mi == t - 1: tau[u] = t - 1               # boundary gate of the last layer: to the hi side
                        else: tau[x] = mi + 1                        # earlier gate: its other end comes to the lo side
                        ch = True
        if not ch: break
    assert consistent(Cw, tau)
    if labels:
        base = Cut(Cw, tau)
        for w in sorted(base.DM & base.denseB):
            if tau[w] != t: continue
            tr = dict(tau); tr[w] = t + 1
            if consistent(Cw, tr) and w not in Cut(Cw, tr).denseB: tau = tr
    return tau

class Cut:
    def __init__(self, Cw, tau):
        self.C, self.tau = Cw, dict(tau); n, M, d, L = Cw["n"], Cw["moments"], Cw["d"], len(Cw["moments"]); assert consistent(Cw, tau)
        lo, hi = [], []                                                # (moment, op)
        for mi, m in enumerate(M):
            for o in m: (lo if mi < tau[o[2]] else hi).append((mi, o))
        if d >= L: raise ValueError("insertion moment outside the circuit")
        self.DM = {q for _, o in lo for q in o[2:]} | {Cw["qm"]}
        self.plo = {w for w in self.DM if tau[w] > d}                  # worldlines whose Pauli is on the lo side; the others on the hi side
        def slot(ops, ws):                                             # the Pauli slots ("P", w) go between moments d - 1 and d
            i = next((j for j, (mi, _) in enumerate(ops) if mi >= d), len(ops)); return ops[:i] + [(d, ("P", w)) for w in ws] + ops[i:]
        self.lo = slot(lo, sorted(self.plo)); hi = slot(hi, [w for w in range(n) if w not in self.plo])
        # backward light cone of the butterfly through the hi side: which gates B needs, which cone worldlines are dense
        S = set(Cw["bf"]); dense = set(Cw["bf"]); need = []
        for mi, o in reversed(hi):
            if o[0] == "P":
                if o[1] in S: need.append((mi, o)); dense.add(o[1])
            elif o[0] == "2q":
                if o[2] in S or o[3] in S: need.append((mi, o)); S |= {o[2], o[3]}
            elif o[2] in S:
                need.append((mi, o))
                if not _isdiag(o[1]): dense.add(o[2])
        self.hi = need[::-1]; self.cone, self.denseB = S, dense; self.labB = S - dense
        self.mid, self.a, self.c = sorted(self.DM & dense), sorted(self.DM - dense), sorted(dense - self.DM)
        self.Lo, self.Hi = self.mid + self.a, self.mid + self.c; self.nm, self.na, self.nc = len(self.mid), len(self.a), len(self.c)
        self.kL, self.kH = len(self.Lo), len(self.Hi); self.pL = {q: j for j, q in enumerate(self.Lo)}; self.pH = {q: j for j, q in enumerate(self.Hi)}
        self.qmL = self.pL[Cw["qm"]]; self.bfH = [self.pH[q] for q in Cw["bf"]]; self.abit = {w: j for j, w in enumerate(self.a)}
        self.labA = sorted(w for w in self.labB if w in self.abit)      # labels carried by the a index; the others sit in |0>
        self._cache = {}
    def sizes(self): return dict(kL=self.kL, kH=self.kH, nm=self.nm, na=self.na, nc=self.nc, labels=len(self.labA), frozen=len(self.labB) - len(self.labA))
    def opsA(self, P):
        """lo-side circuit with the Pauli string P, on Lo-local qubits, in time order"""
        out = []
        for _, o in self.lo:
            if o[0] == "P":
                if P is not None and P[o[1]]: out.append(("1q", PAULI[int(P[o[1]])], self.pL[o[1]]))
            elif o[0] == "1q": out.append(("1q", o[1], self.pL[o[2]]))
            else: out.append(("2q", o[1], self.pL[o[2]], self.pL[o[3]]))
        return out
    def labbits(self, al): return tuple((al >> self.abit[w]) & 1 for w in self.labA)
    def opsV(self, P, bits):
        """hi-side circuit inside the butterfly cone with the Pauli string P, on Hi-local qubits, for the label bits `bits` (labA
        order; labels outside DM have bit 0). Scalar factors are dropped: they cancel in V^dag X V."""
        z = dict(zip(self.labA, bits)); out = []
        for _, o in self.hi:
            if o[0] == "P":
                if P is not None and P[o[1]]: out.append(("1q", PAULI[int(P[o[1]])], self.pH[o[1]]))
            elif o[0] == "1q":
                if o[2] in self.pH: out.append(("1q", o[1], self.pH[o[2]]))
            else:
                u, x = o[2], o[3]; du, dx = u in self.pH, x in self.pH; D = np.diag(o[1])
                if du and dx: out.append(("2q", o[1], self.pH[u], self.pH[x]))
                elif du: b = z.get(x, 0); out.append(("1q", np.diag([D[b], D[2 + b]]), self.pH[u]))
                elif dx: b = z.get(u, 0); out.append(("1q", np.diag([D[2 * b], D[2 * b + 1]]), self.pH[x]))
        return out

def _run(v, ops, k, dag):
    for o in (reversed(ops) if dag else ops):
        G = o[1].conj().T if dag else o[1]
        if o[0] == "1q": ap1(v, G, o[2], k)
        else: ap2(v, G, o[2], o[3], k)

class Dense:
    """numpy reference of the chain on the full W[c, a, mid] array (small n)"""
    def __init__(self, Cw, tau): self.K = Cut(Cw, tau)
    def c4(self, P1=None, P2=None):
        K = self.K; NA, NC, NM = 1 << K.na, 1 << K.nc, 1 << K.nm; Ps = {1: P1, 2: P2}
        def B(W, e):
            for al in range(NA):
                ops = K.opsV(Ps[e], K.labbits(al)); blk = np.ascontiguousarray(W[:, al, :]).reshape(-1); _run(blk, ops, K.kH, False)
                for j in K.bfH: ap1(blk, PX, j, K.kH)
                _run(blk, ops, K.kH, True); W[:, al, :] = blk.reshape(NC, NM)
        def M(W, eo, ei):
            oi, oo = K.opsA(Ps[ei]), K.opsA(Ps[eo])
            for g in range(NC):
                blk = W[g].reshape(-1).copy(); _run(blk, oi, K.kL, True); ap1(blk, PZ, K.qmL, K.kL); _run(blk, oo, K.kL, False); W[g] = blk.reshape(NA, NM)
        phi = np.zeros(1 << K.kL, complex); phi[0] = 1; _run(phi, K.opsA(P1), K.kL, False)
        W = np.zeros((NC, NA, NM), complex); W[0] = phi.reshape(NA, NM); B(W, 1); M(W, 2, 1); B(W, 2); W3 = W.copy(); M(W, 2, 2)
        return float(np.vdot(W3, W).real)

class GenOps:
    """mixin for hg_gpu.Engine and its descendants: the generalized operators. The stage code sets self.al before B and self.mm
    (out, in) before M; B(v, P) keeps the engine's signature (P is the branch's P1 or P2, already on the worldline-frame qubits)."""
    def setup_cut(self, Cw, tau, P1, P2):
        K = self.K = Cut(Cw, tau); self.nm, self.na, self.nc, self.kL, self.kH = K.nm, K.na, K.nc, K.kL, K.kH
        self.Ps = {1: P1, 2: P2}; self.al, self.mm = 0, (2, 1); self._oa, self._ov = {}, {}
    def _A(self, e):
        if e not in self._oa: self._oa[e] = [self.K.opsA(self.Ps[e])]              # one "moment": the engine's run() takes moments
        return self._oa[e]
    def _V(self, e, al):
        key = (e, self.K.labbits(al))
        if key not in self._ov: self._ov[key] = [self.K.opsV(self.Ps[e], key[1])]
        return self._ov[key]
    def _e(self, P): return 2 if (P is self.Ps[2] and self.Ps[1] is not self.Ps[2]) else 1
    def B(self, v, P):
        g = self.gt; ops = self._V(self._e(P), self.al); g.run(v, ops, self.kH, False)
        for j in self.K.bfH: g.g1(v, PX, j, self.kH)
        g.run(v, ops, self.kH, True)
    def M(self, v):
        g = self.gt; eo, ei = self.mm; g.run(v, self._A(ei), self.kL, True); g.g1(v, PZ, self.K.qmL, self.kL); g.run(v, self._A(eo), self.kL, False)
    def phi0(self):
        xp = self.xp; v = xp.zeros(1 << self.kL, dtype=self.dt); v[0] = 1; self.gt.run(v, self._A(1), self.kL, False); return v

TWO_PI_16 = 2 * np.pi / 65536
_TK = []
class BigBlock:
    """chunked device routines for the distributed engine, so that a dense block needs little more than itself on the card.
    The routines of hg_dist / hg_dist3 make block-sized temporaries (|x| as float32, a float64 random number per entry, the float16
    to complex conversion, the product inside vdot): about five blocks at the peak, which a 2^31 block does not have on 80 GB.
    Same rules as the originals (threshold from the vector before the draws; entries >= tau kept, smaller ones kept with probability
    |x| / tau at modulus tau); the random stream is consumed chunk by chunk, so the draws differ from a one-shot call.
    Blocks of at most HGT_CH x 8 entries go through the original routines."""
    CH = int(os.environ.get("HGT_CH", 1 << 27))
    def _big(self, x): return self.xp is not np and x.size > 8 * self.CH
    def trim(self):
        """hand the pool's free chunks back to the device (stage boundaries: the cached chunks of one stage have other sizes than the next needs)"""
        if self.xp is not np: self.xp.get_default_memory_pool().free_all_blocks()
    def zeros(self, n):
        xp = self.xp
        if xp is np: return np.zeros(n, dtype=self.dt)
        try: return xp.zeros(n, dtype=self.dt)
        except xp.cuda.memory.OutOfMemoryError:
            self.trim(); return xp.zeros(n, dtype=self.dt)
    def norm2(self, v):
        xp = self.xp; s = 0.0
        for i in range(0, v.size, self.CH):
            y = v[i:i + self.CH]; s += float(xp.sum(y.real.astype(xp.float64) ** 2) + xp.sum(y.imag.astype(xp.float64) ** 2))
        return s
    def f16c(self, w, sc):
        """scaled float16 pairs (..., 2) -> complex vector, the same arithmetic as the stage-2b line of hg_dist3"""
        xp = self.xp; w = w.reshape(-1, 2); v = xp.empty(w.shape[0], dtype=self.dt)
        for i in range(0, v.size, self.CH):
            y = w[i:i + self.CH]; v[i:i + self.CH] = ((y[:, 0].astype(xp.float32) + 1j * y[:, 1].astype(xp.float32)) / sc).astype(self.dt)
        return v
    def tau_for(self, x, target):
        if not self._big(x): return super().tau_for(x, target)
        xp = self.xp; CH = self.CH; n = x.size
        if not _TK: _TK.append(xp.ReductionKernel("T y, float64 it", "float64 c", "min(1.0, (double)abs(y) * it)", "a + b", "c = a", "0", "hgt_tau_count"))
        k = _TK[0]; amax, nnz, ssum = 0.0, 0, 0.0
        for i in range(0, n, CH):
            a = xp.abs(x[i:i + CH]); amax = max(amax, float(a.max())); nnz += int(xp.count_nonzero(a)); ssum += float(a.sum(dtype=xp.float64)); del a
        if target >= nnz or amax == 0: return 0.0
        lo, hi = amax * 1e-12, max(amax, ssum / target); rows = int(np.gcd(CH, 4096))
        for _ in range(60):
            t = (lo * hi) ** 0.5; c = 0
            for i in range(0, n, CH): c = c + k(x[i:i + CH].reshape(rows, -1), 1.0 / t, axis=1).sum()
            lo, hi = (t, hi) if float(c) > target else (lo, t)
        return hi
    def draw(self, x, tau, seedv):
        if not self._big(x): return super().draw(x, tau, seedv)
        xp = self.xp; CH = self.CH; h = lambda y: y.get(); ph16 = os.environ.get("PHASE16", "0") == "1"
        rng = xp.random.default_rng(np.random.SeedSequence(seedv).generate_state(1)[0]); IH, VH, IL, PL = [], [], [], []
        for i in range(0, x.size, CH):
            y = x[i:i + CH]; a = xp.abs(y)
            if tau <= 0: hi = a > 0; il = xp.zeros(0, dtype=xp.int64)
            else:
                u = rng.random(y.size, dtype=xp.float64); hi = a >= tau; lo = (~hi) & (u * tau < a); il = xp.flatnonzero(lo); del u, lo
            ih = xp.flatnonzero(hi); vh = y[ih]
            if ph16:
                pl = (xp.rint(xp.angle(y[il]).astype(xp.float64) / TWO_PI_16).astype(xp.int64) % 65536).astype(xp.uint16)
                IL.append(h(il) + i); PL.append(h(pl))
            else:
                ih = xp.concatenate([ih, il]); vh = xp.concatenate([vh, y[il] * (tau / a[il])]) if il.size else vh; o = xp.argsort(ih); ih, vh = ih[o], vh[o]
            IH.append(h(ih) + i); VH.append(h(vh)); del a, hi, ih, vh, il
        xp.get_default_memory_pool().free_all_blocks()
        cat = lambda L, dt: np.concatenate(L).astype(dt) if L else np.zeros(0, dt)
        return cat(IH, np.uint32), np.concatenate(VH), cat(IL, np.uint32), cat(PL, np.uint16)
