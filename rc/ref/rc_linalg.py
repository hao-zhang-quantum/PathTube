"""Dense-vector kernels shared by all methods of rc/ref: gates, Pauli strings, top-m selection, correlation, SNR and MPS parameter count.
Bit q of the dense index = qubit q; in C order qubit q is therefore tensor axis n-1-q."""
import numpy as np
PX = np.array([[0, 1], [1, 0]], complex); PY = np.array([[0, -1j], [1j, 0]], complex); PZ = np.diag([1.0, -1.0]).astype(complex)

def ap1(v, G, q, n):                                             # 2x2 gate on qubit q, in place
    w = v.reshape(1 << (n - 1 - q), 2, 1 << q); a0 = w[:, 0, :].copy(); a1 = w[:, 1, :]
    w[:, 0, :] = G[0, 0] * a0 + G[0, 1] * a1; w[:, 1, :] = G[1, 0] * a0 + G[1, 1] * a1
def ap2(v, G, a, b, n):                                          # 4x4 gate on (a, b), basis |a b> with a the higher bit of G
    hi, lo = max(a, b), min(a, b)
    w = v.reshape(1 << (n - 1 - hi), 2, 1 << (hi - lo - 1), 2, 1 << lo); blocks = {}
    for ba in (0, 1):
        for bb in (0, 1):
            ih, il = (ba, bb) if a == hi else (bb, ba); blocks[(ba, bb)] = w[:, ih, :, il, :].copy()
    for ba in (0, 1):
        for bb in (0, 1):
            ih, il = (ba, bb) if a == hi else (bb, ba); r = 2 * ba + bb
            w[:, ih, :, il, :] = G[r, 0] * blocks[(0, 0)] + G[r, 1] * blocks[(0, 1)] + G[r, 2] * blocks[(1, 0)] + G[r, 3] * blocks[(1, 1)]
def pauli_string(v, P, n):                                       # P[q] in {0: I, 1: X, 2: Y, 3: Z}
    for q, p in enumerate(P):
        if p: ap1(v, (PX, PY, PZ)[p - 1], q, n)
KEPT = [0.0]                                                     # largest (kept nonzero entries)/m seen in this process
def topm_set(score, m):                                          # boolean mask of the m largest scores (ties at the threshold kept)
    if m >= score.size: return None
    thr = np.partition(score, -m)[-m]; kk = score >= thr
    KEPT[0] = max(KEPT[0], np.count_nonzero(kk & (score > 0)) / m); return kk   # > 1 only if nonzero scores tie at the threshold
def pear(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float("nan") if a.std() < 1e-14 or b.std() < 1e-14 else float(np.corrcoef(a, b)[0, 1])
def snr(r): return float("nan") if not np.isfinite(r) else (float("inf") if r >= 1 else 1 / np.sqrt(2 * (1 - r)))
def mps_params(n, chi):                                          # sum_l chi_{l-1} 2 chi_l, bonds capped by 2^min(l, n-l)
    D = [min(chi, 2 ** min(l, n - l)) for l in range(n + 1)]; return sum(D[l - 1] * 2 * D[l] for l in range(1, n + 1))
