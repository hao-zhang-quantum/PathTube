#!/usr/bin/env python3
"""Hourglass (waist) engine for one GPU with compact host storage of the samples. Same chain, estimator and thresholds as hg_gpu.py. The
distributed engines import only the phase unit TWO_PI_16 from this file; the storage format explained here (Blk) is also theirs.
  - a sample is a list of blocks; block g holds uint32 local indices (sorted) and complex64 values. w2 samples are stored by c-block
    (Lo-local index a 2^nm + mid), w3 samples by a-block (Hi-local index c 2^nm + mid). Inside a block the high bits of the local index
    are the other label, so the regrouping between stages is a table of segment offsets, not a global argsort (with 1.4e10 int64 keys
    the argsort plus its copies would dominate the host time, and int64 keys cost 4 B more per entry than uint32 local indices).
  - W1F16=1 stores the exact w1 slice as scaled float16 pairs (4 B per entry instead of 8), so the same host memory holds a slice
    twice as large and stage 2 recomputes B half as often. The rounding (relative 2^-11 per entry, deterministic) is tiny next to the
    sampling noise.
  - W1DISK=path keeps the whole exact w1 in a memory-mapped file (S forced to 1): each a writes NC strided pieces of 2^nm entries,
    each c-block reads one contiguous NA x 2^nm slab; at n = 40 with W1F16 the file is 4.4 TB, written and read
    once per value instead of recomputing B S times. The file is removed when stage 2 ends.
  - PHASE16=1 stores the sampled small entries as 16-bit phases (class Blk).
usage (library): est, info = run(C, P1, P2, m, R, S, seed, xp, dtype, allpairs)"""
import os, time, numpy as np
from hg_gpu import Engine, n2

TWO_PI_16 = 2 * np.pi / 65536

class Blk:
    """one block of a sample: entries at or above tau as (uint32 local index, complex64); with PHASE16=1 the entries below tau, whose
    modulus is exactly tau after the unbiased draw, as (uint32 local index, uint16 phase) and the block's tau (6 B per entry instead of
    12). Phase rounding to 2 pi / 65536 moves each such value by at most 4.8e-5 relative, deterministically."""
    __slots__ = ("lh", "vh", "ll", "pl", "tau", "oh", "ol")
    def __init__(self, lh, vh, ll=None, pl=None, tau=0.0):
        self.lh, self.vh, self.tau = lh, vh, tau
        self.ll = np.zeros(0, np.uint32) if ll is None else ll; self.pl = np.zeros(0, np.uint16) if pl is None else pl
    @property
    def size(self): return self.lh.size + self.ll.size
    def norm2(self): return n2(self.vh) + self.tau ** 2 * self.ll.size
    def index(self, nm, No):                            # segment offsets by the other label (high bits of the local index)
        o = np.arange(No + 1, dtype=np.uint32)
        self.oh = np.searchsorted(self.lh >> np.uint32(nm), o); self.ol = np.searchsorted(self.ll >> np.uint32(nm), o)
    def seg(self, o, dt):
        """(local index, value) of the entries whose other label is o"""
        h0, h1, l0, l1 = self.oh[o], self.oh[o + 1], self.ol[o], self.ol[o + 1]
        if l1 == l0: return self.lh[h0:h1], self.vh[h0:h1]
        v = (self.tau * np.exp(1j * TWO_PI_16 * self.pl[l0:l1].astype(np.float64))).astype(dt)
        return np.concatenate([self.lh[h0:h1], self.ll[l0:l1]]), np.concatenate([self.vh[h0:h1], v])

class Engine2(Engine):
    def pack(self, x, tau, rng):
        """unbiased compression of a dense device block -> Blk on the host"""
        xp = self.xp; h = (lambda y: y.get()) if xp is not np else (lambda y: y)
        if tau <= 0 or os.environ.get("PHASE16", "0") != "1":
            i, v = self.compress(x, tau, rng); return Blk(i.astype(np.uint32), v)
        a = xp.abs(x); u = rng.random(x.size, dtype=xp.float64) if xp is not np else rng.random(x.size)
        hi = a >= tau; lo = (~hi) & (u * tau < a)
        ih = xp.flatnonzero(hi); il = xp.flatnonzero(lo)
        q = xp.rint(xp.angle(x[il]).astype(xp.float64) / TWO_PI_16).astype(xp.int64) % 65536
        return Blk(h(ih).astype(np.uint32), h(x[ih]), h(il).astype(np.uint32), h(q.astype(xp.uint16)), float(tau))
    def stage2(self, P1, m, R, S, rngs):
        """R compressed samples of w2 = M B1 phi0, each a list of NC Blk (Lo-local index a 2^nm + mid)"""
        xp, nm, na, nc = self.xp, self.nm, self.na, self.nc; NA, NC, NM = 1 << na, 1 << nc, 1 << nm
        f16 = os.environ.get("W1F16", "0") == "1"; sc = float(2.0 ** ((na + nc + nm) / 2))     # |w1| = 1: entries ~ 2^(-n/2)
        dk = os.environ.get("W1DISK", "")                                       # file path: exact w1 on disk, one slice (S = 1)
        if dk: S = 1
        ph = self.phi0().reshape(NA, NM); per = -(-NC // S); out = [[None] * NC for _ in range(R)]; tau = 0.0
        shp, dtp = ((per, NA, NM, 2) if f16 else (per, NA, NM)), (np.float16 if f16 else self.dt)
        Wbuf = np.memmap(dk, dtype=dtp, mode="w+", shape=shp) if dk else np.empty(shp, dtype=dtp)
        for s in range(S):
            c0, c1 = s * per, min(NC, (s + 1) * per)
            if c0 >= c1: break
            for al in range(NA):
                v = xp.zeros(1 << self.kH, dtype=self.dt); v[:NM] = ph[al]; self.B(v, P1)
                blk = v.reshape(NC, NM)[c0:c1]
                if f16:
                    if float(xp.abs(blk).max()) * sc > 6e4: raise OverflowError("W1F16: scaled w1 entry above float16 range")
                    blk = xp.stack([(blk.real * sc).astype(xp.float16), (blk.imag * sc).astype(xp.float16)], axis=-1)
                Wbuf[:c1 - c0, al] = blk.get() if xp is not np else blk
            for g in range(c0, c1):
                w = xp.asarray(Wbuf[g - c0])
                v = ((w[..., 0].astype(xp.float32) + 1j * w[..., 1].astype(xp.float32)) / sc).astype(self.dt).reshape(-1) if f16 else w.reshape(-1)
                self.M(v); tau = 0.0 if m is None else self.tau_for(v, m * float(xp.vdot(v, v).real))
                for r in range(R):
                    out[r][g] = self.pack(v, tau, rngs[r])
        if dk: Wbuf.flush()
        del Wbuf
        if dk: os.remove(dk)
        return out, tau
    def stage3(self, w2, P2, m, rng):
        """w3 = B2 w2 a-block by a-block; w2 (list of c-blocks) is emptied here. -> list of NA blocks (uint32 Hi-local index, complex64)"""
        xp, nm, na, nc = self.xp, self.nm, self.na, self.nc; NA, NC, NM = 1 << na, 1 << nc, 1 << nm
        for b in w2: b.index(nm, NA)
        tot = sum(b.norm2() for b in w2); out = [None] * NA
        for a_ in range(NA):
            segs = [(g, w2[g].seg(a_, self.dt)) for g in range(NC)]; segs = [(g, l, v) for g, (l, v) in segs if l.size]
            if not segs: out[a_] = Blk(np.zeros(0, np.uint32), np.zeros(0, self.dt)); continue
            hl = np.concatenate([(l & np.uint32(NM - 1)).astype(np.int64) | (g << nm) for g, l, _ in segs])
            am = np.concatenate([v for _, _, v in segs]); del segs
            v = xp.zeros(1 << self.kH, dtype=self.dt); v[xp.asarray(hl)] = xp.asarray(am); self.B(v, P2)
            share = n2(am) / tot; tau = 0.0 if m is None else self.tau_for(v, m * share)
            out[a_] = self.pack(v, tau, rng)
        w2.clear()
        return out
    def cross_all(self, W):
        """X[i, j] = Re <W_i|M|W_j>, c-block by c-block; W = list of R w3 samples (lists of a-blocks)"""
        xp, nm, na, nc = self.xp, self.nm, self.na, self.nc; NA, NC, NM = 1 << na, 1 << nc, 1 << nm; R = len(W); X = np.zeros((R, R))
        for w in W:
            for b in w: b.index(nm, NC)
        for c in range(NC):
            parts = []
            for w in W:
                segs = [(a_, w[a_].seg(c, self.dt)) for a_ in range(NA)]; segs = [(a_, l, v) for a_, (l, v) in segs if l.size]
                if not segs: parts.append(None); continue
                ll = np.concatenate([(l & np.uint32(NM - 1)).astype(np.int64) | (a_ << nm) for a_, l, _ in segs])
                parts.append((xp.asarray(ll), xp.asarray(np.concatenate([v for _, _, v in segs]))))
            for j in range(R):
                if parts[j] is None: continue
                vb = xp.zeros(1 << self.kL, dtype=self.dt); vb[parts[j][0]] = parts[j][1]; self.M(vb)
                for i in range(R):
                    if i == j or parts[i] is None: continue
                    X[i, j] += float(xp.vdot(parts[i][1], vb[parts[i][0]]).real)
        return X

def run(C, P1, P2, m, R, S, seed, xp=np, dtype=np.complex128, allpairs=True):
    """all-pairs estimator only (R >= 2): returns ([X[0,1], X[2,3], ...], info with X, n2, n3, t); R = 1 with m None gives <w3|M|w3>"""
    T = [time.time()]; E = Engine2(C, xp, dtype); mk = (lambda s: xp.random.default_rng(s)) if xp is not np else np.random.default_rng
    w2, tau2 = E.stage2(P1, m, R, S, [mk(seed + 1000 * r) for r in range(R)]); T.append(time.time())
    n2s = [sum(b.size for b in w) for w in w2]
    w3 = [E.stage3(w2[r], P2, m, mk(seed + 1000 * r + 1)) for r in range(R)]; T.append(time.time())
    info = dict(tau2=tau2, n2=n2s, n3=[sum(b.size for b in w) for w in w3])
    if R == 1:                                          # exactness gate: <w3|M|w3> through the same c-block gather
        X = E.cross_all([w3[0], w3[0]]); ests = [X[0, 1]]
    else: X = E.cross_all(w3); ests = [X[2 * i, 2 * i + 1] for i in range(R // 2)]
    info["X"] = X; T.append(time.time()); info["t"] = [round(b - a, 1) for a, b in zip(T, T[1:])]
    return ests, info
