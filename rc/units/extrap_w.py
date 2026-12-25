#!/usr/bin/env python3
"""Estimators of the off-diagonal value from truncated runs. Y = C4 of one branch, w = its discarded weight, off = Y of branch 0 - mean of Y over
the inserted branches. Every branch is corrected on its own, before off is formed, because branch 0 has a lower w than the inserted ones.
one_point: Y / (1 - w)^a, one value of m. two_point: linear in w to w = 0, two values of m. The exponent a = 0.75 was fitted at 23 and 27 qubits
(3x3 units) and tested at 31; it is not tested beyond.
usage: python extrap_w.py A.tsv [B.tsv ...]   rows as written by rho_unit_branch.py or rho_sparse_branch.py
env:   UNIT (3x3), A (0.75), NIN (inserted branches used, default all), PUB_NQ (compare with Google's published values of this size; needs GZIP)"""
import os, sys, glob, numpy as np
def one_point(y, w, a=0.75): return y / (1 - w) ** a
def two_point(y_lo, w_lo, y_hi, w_hi): return y_hi + (y_hi - y_lo) * w_hi / (w_lo - w_hi)
def off(y): return y[..., 0] - y[..., 1:].mean(-1)
def within_sd(y):
    """rms over circuits of the spread of the inserted branches inside one circuit; s / sqrt(k) is the sampling error of the diagonal part"""
    return float(np.sqrt(np.mean(y[:, 1:].std(1, ddof=1) ** 2)))
def read(files, unit):
    V = {}
    for fn in files:
        for l in open(fn):
            if l.startswith("#"): continue
            r = l.rstrip("\n").split("\t")
            if len(r) >= 6 and r[2] == unit: V[(int(r[0]), int(r[1]), int(r[3]))] = (float(r[4]), float(r[5]))
    return V
def table(V, m, nin):
    ks = sorted({k for k, _, x in V if x == m and all((k, b, m) in V for b in range(nin + 1))})
    return ks, np.array([[V[(k, b, m)][0] for b in range(nin + 1)] for k in ks]), np.array([[V[(k, b, m)][1] for b in range(nin + 1)] for k in ks])
if __name__ == "__main__":
    fs = [f for a in sys.argv[1:] for f in glob.glob(a)]; V = read(fs, os.environ.get("UNIT", "3x3")); a = float(os.environ.get("A", "0.75")); ms = sorted({x for _, _, x in V})
    nin = int(os.environ.get("NIN", str(max(b for _, b, _ in V)))); pub = None; res = {}
    if os.environ.get("PUB_NQ"):
        from google_circ import published_offdiag
        pub = published_offdiag(int(os.environ["PUB_NQ"]))
    snr = lambda e, ks: 1 / np.sqrt(2 * (1 - np.corrcoef(pub[ks], e)[0, 1]))
    for m in ms:
        ks, y, w = table(V, m, nin); res[m] = (ks, y, w)
        if len(ks) < 3: continue
        o1, o0 = off(one_point(y, w, a)), off(y); line = f"m {m}: circuits {len(ks)} mean w {w.mean():.3f} within-circuit sd {within_sd(one_point(y, w, a)):.5f}"
        if pub is not None: line += f" | SNR raw {snr(o0, ks):.2f} one-point {snr(o1, ks):.2f}, error {pub[ks].std() / snr(o1, ks):.4f}"
        print(line)
    for i, lo in enumerate(ms):
        for hi in ms[i + 1:]:
            ks = sorted(set(res[lo][0]) & set(res[hi][0]))
            if len(ks) < 3 or pub is None: continue
            A, B = [[res[x][0].index(k) for k in ks] for x in (lo, hi)]; e = off(two_point(res[lo][1][A], res[lo][2][A], res[hi][1][B], res[hi][2][B])); print(f"two-point {lo} > {hi}: circuits {len(ks)} SNR {snr(e, ks):.2f}, error {pub[ks].std() / snr(e, ks):.4f}")
