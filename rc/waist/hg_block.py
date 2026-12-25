#!/usr/bin/env python3
"""Hourglass (waist) engine, CPU reference: the splitting of the echo into two halves, the index layout and the compression rule that all
other hg_* and hgt_* files follow. This file keeps the whole state dense (n <= 27 on a CPU node); the streamed GPU version is hg_gpu.py.

Cut U at the insertion moment d. Lo = qubits touched by U[:d] (plus the measured qubit), Hi = qubits touched by U[d:] (plus the butterflies).
a = Lo - Hi, c = Hi - Lo, mid = Lo & Hi. B = P U_hi^dag X U_hi P acts on Hi only (the Pauli string's a part squares out), M = U_lo Z U_lo^dag
on Lo only. So B is block diagonal over the 2^|a| labels of a (each block a 2^|Hi| vector, computed exactly), M over the 2^|c| labels of c.
C4 = <w3|M|w3>, w1 = B1 U_lo|0>, w2 = M w1, w3 = B2 w2. Only the regroupings between a-blocks and c-blocks (after w1, w2, w3) can compress.
State layout W[c, a, mid] (C order), so a c-block W[g] flattened is the Lo-local vector (index a 2^nm + mid; local qubit j = Lo[j],
Lo = mid + a) and an a-block W[:, al, :] flattened is the Hi-local vector (index c 2^nm + mid, Hi = mid + c).
Compression (unbiased): threshold tau with expected kept count m; |x| >= tau kept, |x| < tau kept with probability |x|/tau and
set to modulus tau. Any tau chosen independently of the draws keeps the estimate unbiased; only the kept count fluctuates.
Library only (class Hourglass, functions tau_of, compress). rc/units must be on PYTHONPATH, or its path in PT_UNITS."""
import os, sys, numpy as np
sys.path.insert(0, os.environ.get("PT_UNITS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "units")))
from google_circ import PX, PY, PZ, ap1, ap2

def split(C):
    M, d, L = C["moments"], C["d"], len(C["moments"])
    def sup(lo, hi):
        s = set()
        for mm in M[lo:hi]:
            for o in mm: s.update(o[2:4] if o[0] == "2q" else [o[2]])
        return s
    lo = sup(0, d) | {C["qm"]}; hi = sup(d, L) | set(C["bf"])
    assert lo | hi == set(range(C["n"])), "a qubit outside both halves"
    mid = sorted(lo & hi); a = sorted(lo - hi); c = sorted(hi - lo)
    return dict(mid=mid, a=a, c=c, Lo=mid + a, Hi=mid + c)

def local_ops(C, lo, hi, order):
    """gates of moments lo..hi-1 with qubits renamed to positions in `order`; every gate must lie inside it"""
    pos = {q: j for j, q in enumerate(order)}; out = []
    for mm in C["moments"][lo:hi]:
        out.append([(o[0], o[1], pos[o[2]]) if o[0] == "1q" else (o[0], o[1], pos[o[2]], pos[o[3]]) for o in mm])
    return out
def run_ops(v, ops, k, dag):
    for mm in (reversed(ops) if dag else ops):
        for o in (reversed(mm) if dag else mm):
            G = o[1].conj().T if dag else o[1]
            if o[0] == "1q": ap1(v, G, o[2], k)
            else: ap2(v, G, o[2], o[3], k)

class Hourglass:
    def __init__(self, C):
        self.C = C; S = split(C); self.S = S; d, L = C["d"], len(C["moments"])
        self.nm, self.na, self.nc = len(S["mid"]), len(S["a"]), len(S["c"]); self.kL, self.kH = len(S["Lo"]), len(S["Hi"])
        self.opsL = local_ops(C, 0, d, S["Lo"]); self.opsH = local_ops(C, d, L, S["Hi"])
        self.qmL = S["Lo"].index(C["qm"]); self.bfH = [S["Hi"].index(q) for q in C["bf"]]
    def pauli_H(self, v, P):                            # the Hi part of a Pauli string, on a Hi-local vector
        if P is None: return
        for j, q in enumerate(self.S["Hi"]):
            if P[q]: ap1(v, (PX, PY, PZ)[P[q] - 1], j, self.kH)
    def B(self, v, P):                                  # P U_hi^dag X U_hi P on one a-block (in place)
        self.pauli_H(v, P); run_ops(v, self.opsH, self.kH, False)
        for j in self.bfH: ap1(v, PX, j, self.kH)
        run_ops(v, self.opsH, self.kH, True); self.pauli_H(v, P)
    def Mop(self, v):                                   # U_lo Z U_lo^dag on one c-block (in place)
        run_ops(v, self.opsL, self.kL, True); ap1(v, PZ, self.qmL, self.kL); run_ops(v, self.opsL, self.kL, False)
    def phi0(self):
        v = np.zeros(1 << self.kL, complex); v[0] = 1; run_ops(v, self.opsL, self.kL, False); return v
    def apply_B(self, W, P):                            # every a-block
        for al in range(1 << self.na):
            blk = np.ascontiguousarray(W[:, al, :]).reshape(-1); self.B(blk, P); W[:, al, :] = blk.reshape(1 << self.nc, 1 << self.nm)
    def apply_M(self, W):                               # every c-block
        for g in range(1 << self.nc):
            blk = W[g].reshape(-1).copy(); self.Mop(blk); W[g] = blk.reshape(1 << self.na, 1 << self.nm)
    def w1(self, P1):
        W = np.zeros((1 << self.nc, 1 << self.na, 1 << self.nm), complex); W[0] = self.phi0().reshape(1 << self.na, 1 << self.nm)
        self.apply_B(W, P1); return W
    def w3(self, W1, P2, comp):                         # comp(stage, W) -> W, stages 1 (w1), 2 (w2), 3 (w3)
        W = comp(1, W1.copy()); self.apply_M(W); W = comp(2, W); self.apply_B(W, P2); return comp(3, W)
    def cross(self, WA, WB):                            # Re <WA|M|WB>, c-block by c-block
        s = 0.0
        for g in range(1 << self.nc):
            blk = WB[g].reshape(-1).copy(); self.Mop(blk); s += np.vdot(WA[g].reshape(-1), blk).real
        return float(s)

def tau_of(a, m):
    s = np.sort(a, axis=None)[::-1]; cs = np.cumsum(s[::-1])[::-1]; M = int(m); j = np.arange(M); t = cs[:M] / (m - j); ok = s[:M] < t
    return float(t[np.argmax(ok)]) if ok.any() else 0.0
def compress(W, m, rng):
    a = np.abs(W); t = tau_of(a, m); lo = a < t; keep = rng.random(W.shape) < a / max(t, 1e-300)
    out = W.copy(); sel = lo & keep; out[sel] *= t / a[sel]; out[lo & ~keep] = 0; return out
