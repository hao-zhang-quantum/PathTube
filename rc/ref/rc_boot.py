#!/usr/bin/env python3
"""Paired bootstrap over circuits for the tables written by rc_compare.py (TSV=...). Tables of the same circuits are merged by circuit; for
every method the off-diagonal SNR = 1 / sqrt(2 (1 - rho)) is printed with a 68% interval, and for every pair A:B the difference SNR(A) - SNR(B),
its 68% interval and the fraction of resamples in which it is <= 0. Both methods of a pair see the same resampled circuits.
usage: python rc_boot.py a.tsv [b.tsv ...] [-- methodA:methodB ...]      method = a column name without "off_", e.g. pt_layer_pfno_80000"""
import sys, numpy as np
args = sys.argv[1:]; k = args.index("--") if "--" in args else len(args); files, pairs = args[:k], args[k + 1:]
cols = {}; ex = None
for f in files:
    h = open(f).readline().rstrip("\n").split("\t"); a = np.loadtxt(f, skiprows=1, delimiter="\t")
    a = a[np.argsort(a[:, 0])]; e = a[:, h.index("off_exact")]
    if ex is None: ex = e
    assert np.allclose(ex, e, atol=1e-12), f"{f}: exact values differ (different circuits or samples)"
    for i, c in enumerate(h):
        if c.startswith("off_") and c != "off_exact":
            assert c[4:] not in cols, f"{c} appears in two files"; cols[c[4:]] = a[:, i]
snr = lambda r: 1 / np.sqrt(2 * (1 - min(r, 0.999999)))
def rho(x, idx): return np.corrcoef(ex[idx], x[idx])[0, 1]
rng = np.random.default_rng(0); n = len(ex); B = [rng.integers(0, n, n) for _ in range(4000)]; al = np.arange(n)
for c, x in cols.items():
    s = np.array([snr(rho(x, b)) for b in B]); print(f"{c:24s} SNR {snr(rho(x, al)):5.2f}  [{np.percentile(s,16):.2f}, {np.percentile(s,84):.2f}]")
for p in pairs:
    a, b = p.split(":"); d = np.array([snr(rho(cols[a], i)) - snr(rho(cols[b], i)) for i in B])
    print(f"{a} - {b}: {snr(rho(cols[a], al)) - snr(rho(cols[b], al)):+.2f}  68% [{np.percentile(d,16):+.2f}, {np.percentile(d,84):+.2f}]  P(<=0) {np.mean(d <= 0):.3f}")
