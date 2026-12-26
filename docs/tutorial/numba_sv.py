"""Small state-vector simulator on the CPU for make_data.py: runs the gate list of rc/trunc/wl_fast.gate_word and returns <Z> of one bit."""
import numba as nb, numpy as np


@nb.njit(cache=True)
def one(v, q, G):
    s = 1 << q
    for i in range(0, v.size, 2 * s):
        for j in range(i, i + s): a, b = v[j], v[j + s]; v[j] = G[0, 0] * a + G[0, 1] * b; v[j + s] = G[1, 0] * a + G[1, 1] * b


@nb.njit(cache=True)
def two(v, q0, q1, G):                                               # q0 is the less significant bit of the gate
    lo, hi, a, b = min(q0, q1), max(q0, q1), 1 << q0, 1 << q1; x = np.empty(4, v.dtype)
    for y in range(v.size >> 2):
        y = ((y >> lo) << (lo + 1)) | (y & ((1 << lo) - 1)); y = ((y >> hi) << (hi + 1)) | (y & ((1 << hi) - 1)); i = (y, y | a, y | b, y | a | b)
        for r in range(4): x[r] = v[i[r]]
        for r in range(4): v[i[r]] = G[r, 0] * x[0] + G[r, 1] * x[1] + G[r, 2] * x[2] + G[r, 3] * x[3]


def run_word(word, zbit, W):
    v = np.zeros(1 << W, complex); v[0] = 1
    for q, G in word:
        G = np.ascontiguousarray(G, complex)
        if len(q) == 1: one(v, q[0], G)
        else: two(v, q[0], q[1], G)
    p = np.abs(v) ** 2; return float(p.sum() - 2 * p[(np.arange(p.size) >> zbit) & 1 == 1].sum())
