#!/usr/bin/env python3
"""Hourglass (waist) engine, streamed version for one GPU: only one block (2^|Lo| or 2^|Hi| amplitudes) is dense at a time, and the
compressed samples (replicas) are host lists of (key, amp). Conventions of hg_block.py (W[c, a, mid]; key = mid + a 2^nm + c 2^(nm+na);
Lo-local index = a 2^nm + mid, Hi-local index = c 2^nm + mid).
Chain per branch: w1 = B1 phi0 (exact), w2 = M w1 (exact), then R independent unbiased compressions of w2 (stage 2), per replica
w3 = B2 w2 block by block with an unbiased compression (stage 3), and C4 estimates Re<w3_A|M|w3_B> for the pairs (0,1), (2,3), ...
Stage 2 never stores w1 or w2: c labels are processed in S slices; for each slice every a-block of w1 is recomputed (B1 on phi0's a-row),
its c rows of the slice kept on the host, then each c-block of the slice gets M and R compressions. Cost S x 2^na applications of B.
Thresholds: per block, Sum min(1, |x|/tau) = m x (the block's share of the norm^2 of the vector being compressed; w2 has norm 1, and B
is unitary on an a-block so its share is known from the input). tau depends only on the vector before the draws, which keeps
E[compressed | vector] = vector, so the estimate stays unbiased; the kept count is m up to the L1-vs-L2 mismatch between blocks.
m = None means no compression (exactness gate, small n only). xp = cupy (GPU, complex64 or complex128) or numpy (CPU check).
Environment: FUSE=K (gate fusion, hg_fuse.py; 0 = off).
usage (library): ests, info = run(C, P1, P2, m, R, S, seed, xp, dtype)
Edit only hg_gpu.py: hgt_gpu.py (the same engine with the generalized cut of hgt.py) is generated from it by mk_hgt.py (gate M1)."""
import numpy as np
from hg_block import Hourglass

KSRC = r'''
#include <cupy/complex.cuh>
template<typename T> __device__ void g1(complex<T>* v, const complex<T>* G, int j, long long i) {
    long long lo = i & ((1LL << j) - 1), i0 = ((i >> j) << (j + 1)) | lo, i1 = i0 | (1LL << j);
    complex<T> x0 = v[i0], x1 = v[i1]; v[i0] = G[0] * x0 + G[1] * x1; v[i1] = G[2] * x0 + G[3] * x1; }
template<typename T> __device__ void g2(complex<T>* v, const complex<T>* G, int ja, int jb, long long i) {
    int p = ja < jb ? ja : jb, q = ja < jb ? jb : ja;
    long long t = ((i >> p) << (p + 1)) | (i & ((1LL << p) - 1)); t = ((t >> q) << (q + 1)) | (t & ((1LL << q) - 1));
    long long ia = 1LL << ja, ib = 1LL << jb, k[4] = {t, t | ib, t | ia, t | ia | ib};   // basis |a b>: index 2a + b (a = first qubit)
    complex<T> x[4]; for (int r = 0; r < 4; r++) x[r] = v[k[r]];
    for (int r = 0; r < 4; r++) { complex<T> s = 0; for (int c = 0; c < 4; c++) s += G[4 * r + c] * x[c]; v[k[r]] = s; } }
extern "C" {
__global__ void g1f(complex<float>* v, const complex<float>* G, int j, long long n) { long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (i < n) g1<float>(v, G, j, i); }
__global__ void g1d(complex<double>* v, const complex<double>* G, int j, long long n) { long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (i < n) g1<double>(v, G, j, i); }
__global__ void g2f(complex<float>* v, const complex<float>* G, int ja, int jb, long long n) { long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (i < n) g2<float>(v, G, ja, jb, i); }
__global__ void g2d(complex<double>* v, const complex<double>* G, int ja, int jb, long long n) { long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (i < n) g2<double>(v, G, ja, jb, i); }
}'''

class Gates:
    """apply gates of local op lists on a dense 2^k vector; cupy RawKernels, or rho_table's ap1/ap2 for numpy"""
    def __init__(self, xp, dtype):
        self.xp, self.dt = xp, dtype
        if xp is not np:
            mod = xp.RawModule(code=KSRC, options=("--std=c++17",)); s = "f" if dtype == np.complex64 else "d"
            self.k1, self.k2 = mod.get_function("g1" + s), mod.get_function("g2" + s); self.cache = {}
        import os; K = int(os.environ.get("FUSE", "0")); self.fz = None       # FUSE=K: fused passes of <= K qubits (hg_fuse.py)
        if K > 0 and xp is not np:
            from hg_fuse import Fused; self.fz = Fused(xp, dtype, K)
    def mat(self, G):
        key = (id(G), G.shape)
        if key not in self.cache: self.cache[key] = (G, self.xp.asarray(np.ascontiguousarray(G), dtype=self.dt))
        return self.cache[key][1]
    def g1(self, v, G, j, k):
        if self.xp is np:
            from google_circ import ap1; ap1(v, G, j, k); return
        n = 1 << (k - 1); self.k1(((n + 255) // 256,), (256,), (v, self.mat(G), np.int32(j), np.int64(n)))
    def g2(self, v, G, a, b, k):
        if self.xp is np:
            from google_circ import ap2; ap2(v, G, a, b, k); return
        n = 1 << (k - 2); self.k2(((n + 255) // 256,), (256,), (v, self.mat(G), np.int32(a), np.int32(b), np.int64(n)))
    def run(self, v, ops, k, dag):
        if getattr(self, "fz", None) is not None: self.fz.apply(v, ops, k, dag); return
        for mm in (reversed(ops) if dag else ops):
            for o in (reversed(mm) if dag else mm):
                G = self._dag(o[1]) if dag else o[1]
                if o[0] == "1q": self.g1(v, G, o[2], k)
                else: self.g2(v, G, o[2], o[3], k)
    def _dag(self, G):                                  # keep one conjugate-transpose object per gate so the device cache hits
        if not hasattr(self, "dg"): self.dg = {}
        if id(G) not in self.dg: self.dg[id(G)] = (G, np.ascontiguousarray(G.conj().T))
        return self.dg[id(G)][1]

def n2(x, ch=1 << 24):
    """|x|^2 of a host complex array with float64 accumulation (np.vdot on complex64 accumulates in single precision: at 1.8e9
    entries the total comes out 1.6x low, block shares high, and stage 3 keeps 1.6 m instead of m; the estimate would stay unbiased,
    because tau still depends only on the pre-draw vector)"""
    s = 0.0
    for i in range(0, x.size, ch):
        y = x[i:i + ch]; s += float(np.square(y.real, dtype=np.float64).sum() + np.square(y.imag, dtype=np.float64).sum())
    return s

class Engine:
    def __init__(self, C, xp, dtype):
        self.H = H = Hourglass(C); self.xp, self.dt = xp, dtype; self.gt = Gates(xp, dtype)
        self.nm, self.na, self.nc, self.kL, self.kH = H.nm, H.na, H.nc, H.kL, H.kH
    def B(self, v, P):
        from google_circ import PX, PY, PZ
        H, g = self.H, self.gt
        def pa(v):
            if P is None: return
            for j, q in enumerate(H.S["Hi"]):
                if P[q]: g.g1(v, (PX, PY, PZ)[P[q] - 1], j, self.kH)
        pa(v); g.run(v, H.opsH, self.kH, False)
        for j in H.bfH: g.g1(v, PX, j, self.kH)
        g.run(v, H.opsH, self.kH, True); pa(v)
    def M(self, v):
        from google_circ import PZ
        H, g = self.H, self.gt; g.run(v, H.opsL, self.kL, True); g.g1(v, PZ, H.qmL, self.kL); g.run(v, H.opsL, self.kL, False)
    # --- compression -------------------------------------------------------------------------------------------------------------
    def tau_for(self, x, target):                       # Sum min(1, |x|/tau) = target, by bisection in log tau
        xp = self.xp; a = xp.abs(x).astype(xp.float64); amax = float(a.max())
        if target >= int((a > 0).sum()) or amax == 0: return 0.0
        lo, hi = amax * 1e-12, max(amax, float(a.sum()) / target)   # tau may exceed max |x| (flat block: every entry sampled)
        for _ in range(60):
            t = (lo * hi) ** 0.5; c = float(xp.minimum(1.0, a / t).sum())
            lo, hi = (t, hi) if c > target else (lo, t)
        return hi
    def compress(self, x, tau, rng):                    # -> (local indices, values) on the host; tau 0 keeps every nonzero
        xp = self.xp; a = xp.abs(x)
        if tau <= 0: idx = xp.flatnonzero(a > 0); vals = x[idx]
        else:
            u = rng.random(x.size, dtype=xp.float64) if xp is not np else rng.random(x.size)
            keep = (a >= tau) | (u * tau < a); idx = xp.flatnonzero(keep); vals = x[idx]; ai = a[idx]
            low = ai < tau; vals = xp.where(low, vals * (tau / xp.where(low, ai, 1)), vals)
        h = (lambda y: y.get()) if xp is not np else (lambda y: y)
        return h(idx).astype(np.int64), h(vals)
    # --- chain ----------------------------------------------------------------------------------------------------------------------
    def phi0(self):
        xp = self.xp; v = xp.zeros(1 << self.kL, dtype=self.dt); v[0] = 1; self.gt.run(v, self.H.opsL, self.kL, False); return v
    def stage2(self, P1, m, R, S, rngs):
        """R compressed samples of w2 = M B1 phi0 as host (key, amp) arrays; m None = no compression"""
        xp, nm, na, nc = self.xp, self.nm, self.na, self.nc; NA, NC, NM = 1 << na, 1 << nc, 1 << nm
        ph = self.phi0().reshape(NA, NM); per = -(-NC // S); out = [([], []) for _ in range(R)]; tau = 0.0
        Wbuf = np.empty((per, NA, NM), dtype=self.dt)                   # one host buffer for every slice (fully overwritten each slice)
        for s in range(S):
            c0, c1 = s * per, min(NC, (s + 1) * per)
            if c0 >= c1: break
            W1 = Wbuf[:c1 - c0]                                         # host: rows c0..c1 of w1
            for al in range(NA):
                v = xp.zeros(1 << self.kH, dtype=self.dt); v[:NM] = ph[al]; self.B(v, P1)
                blk = v.reshape(NC, NM)[c0:c1]; W1[:, al, :] = blk.get() if xp is not np else blk
            for g in range(c0, c1):
                v = xp.asarray(W1[g - c0].reshape(-1)); self.M(v)
                tau = 0.0 if m is None else self.tau_for(v, m * float(xp.vdot(v, v).real))   # target = m x block share of |w2|^2 = 1
                for r in range(R):
                    i, val = self.compress(v, tau, rngs[r]); out[r][0].append(i + (g << (nm + na))); out[r][1].append(val)
        del Wbuf, W1
        return [[np.concatenate(k), np.concatenate(a)] for k, a in out], tau
    def stage3(self, kv, P2, m, rng):
        """w3 = B2 w2 a-block by a-block, unbiased compression; host (key, amp). kv = [keys, amps] of one w2 sample, emptied here so the
        sample is freed as soon as it is reordered"""
        xp, nm, na, nc = self.xp, self.nm, self.na, self.nc; NM = 1 << nm; keys, amps = kv; kv.clear()
        al = (keys >> nm) & ((1 << na) - 1); o = np.argsort(al, kind="stable"); keys, amps, al = keys[o], amps[o], al[o]
        bounds = np.searchsorted(al, np.arange((1 << na) + 1)); K, A = [], []; tot = n2(amps)
        for a_ in range(1 << na):
            i0, i1 = bounds[a_], bounds[a_ + 1]
            if i0 == i1: continue
            kk = keys[i0:i1]; hi_local = (kk & (NM - 1)) | ((kk >> (nm + na)) << nm)
            v = xp.zeros(1 << self.kH, dtype=self.dt); v[xp.asarray(hi_local)] = xp.asarray(amps[i0:i1]); self.B(v, P2)
            share = n2(amps[i0:i1]) / tot                                         # B is unitary on the block: its share of |w2|^2
            tau = 0.0 if m is None else self.tau_for(v, m * share)
            j, val = self.compress(v, tau, rng)
            K.append((j & (NM - 1)) | (a_ << nm) | ((j >> nm) << (nm + na))); A.append(val)
        return np.concatenate(K), np.concatenate(A)
    def cross(self, A, B):                              # Re <A|M|B>, c-block by c-block
        xp, nm, na = self.xp, self.nm, self.na; LO = (1 << (nm + na)) - 1; s = 0.0
        def by_c(kv):
            k, a = kv; c = k >> (nm + na); o = np.argsort(c, kind="stable"); return k[o] & LO, a[o], c[o]
        ka, aa, ca = by_c(A); kb, ab, cb = by_c(B)
        for g in np.intersect1d(np.unique(ca), np.unique(cb)):
            ia = slice(*np.searchsorted(ca, [g, g + 1])); ib = slice(*np.searchsorted(cb, [g, g + 1]))
            vb = xp.zeros(1 << self.kL, dtype=self.dt); vb[xp.asarray(kb[ib])] = xp.asarray(ab[ib]); self.M(vb)
            va = xp.zeros(1 << self.kL, dtype=self.dt); va[xp.asarray(ka[ia])] = xp.asarray(aa[ia])
            s += float(xp.vdot(va, vb).real)
        return s
    def cross_all(self, W):                             # X[i, j] = Re <W_i|M|W_j> for every ordered pair, c-block by c-block
        xp, nm, na = self.xp, self.nm, self.na; LO = (1 << (nm + na)) - 1; R = len(W); X = np.zeros((R, R))
        parts = []
        for k, a in W:
            c = k >> (nm + na); o = np.argsort(c, kind="stable"); parts.append((k[o] & LO, a[o], c[o]))
        for g in np.unique(np.concatenate([p[2] for p in parts])):
            sl = [slice(*np.searchsorted(p[2], [g, g + 1])) for p in parts]
            for j in range(R):
                if sl[j].start == sl[j].stop: continue
                vb = xp.zeros(1 << self.kL, dtype=self.dt); vb[xp.asarray(parts[j][0][sl[j]])] = xp.asarray(parts[j][1][sl[j]]); self.M(vb)
                for i in range(R):
                    if i == j or sl[i].start == sl[i].stop: continue
                    X[i, j] += float(xp.vdot(xp.asarray(parts[i][1][sl[i]]), vb[xp.asarray(parts[i][0][sl[i]])]).real)
        return X

def run(C, P1, P2, m, R, S, seed, xp=np, dtype=np.complex128, allpairs=False):
    """disjoint pairs (0,1), (2,3), ... -> ests; allpairs=True also returns X (R x R, diagonal unused): the U-statistic mean over i != j
    is unbiased, and its noise-times-noise part falls as 1 / (R(R-1)/2) instead of 2 / R"""
    import time; T = [time.time()]                      # info["t"]: seconds in stage 2, stage 3, cross
    E = Engine(C, xp, dtype); mk = (lambda s: xp.random.default_rng(s)) if xp is not np else np.random.default_rng
    w2, tau2 = E.stage2(P1, m, R, S, [mk(seed + 1000 * r) for r in range(R)]); T.append(time.time())
    n2s = [int(k.size) for k, _ in w2]
    w3 = [E.stage3(w2[r], P2, m, mk(seed + 1000 * r + 1)) for r in range(R)]; T.append(time.time())
    info = dict(tau2=tau2, n2=n2s, n3=[int(k.size) for k, _ in w3])
    if allpairs and R > 1:
        X = E.cross_all(w3); info["X"] = X; ests = [X[2 * i, 2 * i + 1] for i in range(R // 2)]
    else: ests = [E.cross(w3[2 * i], w3[2 * i + 1]) for i in range(R // 2)] if R > 1 else [E.cross(w3[0], w3[0])]
    T.append(time.time()); info["t"] = [round(b - a, 1) for a, b in zip(T, T[1:])]
    return ests, info
