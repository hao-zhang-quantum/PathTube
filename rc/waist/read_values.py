#!/usr/bin/env python3
"""Readout of rule-D values: off-diagonal echo correlator per circuit and its correlation with a reference.
Inputs (any mix): directories holding n*/values_U.tsv (waist driver tw_dist_k.py: n W circuit seed branch F R U se pairs seconds neg ...) and
vals.jsonl files (direct state vector flip21.py / wl21.py: one record per circuit with off_per_sample). An antithetic partner (NEG=1:
row column neg, else the NEG flag of the tsv header; neg in a JSON record) counts as its own sample (seed + 100000).
Per circuit: off = C4(branch 0) - mean of the Pauli-pair branches, averaged over its sign samples; only circuits with the smallest
common number of samples are used and the number left out is printed. A value met twice (same circuit, seed, branch) is used once if
the two agree and refused if they differ.
Reference: Google's exact values for n <= 40 (google_circ.published_offdiag), the processor values for 65 qubits (device_offdiag).
Prints rho (Pearson over circuits), SNR = 1/sqrt(2(1 - rho)), and for 65 qubits also rho/rho_dev and the SNR against the exact values for
an assumed device SNR (DEV_SNR, default 3.5; rho_dev = 1 - 1/(2 DEV_SNR^2)) with a bootstrap over circuits; sd ratio and slope.
usage: python read_values.py PATH [PATH ...]      env: DEV_SNR, NBOOT (2000), GZIP / GCACHE as for google_circ"""
import sys, os, json, glob, numpy as np
from google_circ import published_offdiag, device_offdiag
def read(paths):
    V, J, n0, W0 = {}, {}, set(), set()
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "n*", "values_U.tsv"))) if os.path.isdir(p) else [p]
        for f in files:
            if f.endswith(".tsv"):
                negf = 0
                for l in open(f):
                    if l.startswith("# tw_dist"): negf = int(" NEG=1" in l); continue
                    if l.startswith("#") or not l.strip(): continue
                    c = l.rstrip("\n").split("\t"); neg = int(c[11]) if len(c) > 11 else negf      # rows of older files have no neg column: header
                    n0.add(int(c[0])); W0.add(int(c[1])); key = (int(c[2]), int(c[3]) + (100000 if neg else 0), int(c[4]))
                    assert V.get(key, float(c[7])) == float(c[7]), f"{f}: value {key} differs from the same value in another input"; V[key] = float(c[7])
            else:
                for l in open(f):
                    r = json.loads(l); n0.add(r["n"]); W0.add(r["W"])
                    for j, v in enumerate(r["off_per_sample"]):
                        key = (r["k"], r["seed0"] + j + (100000 if r.get("neg") else 0)); assert J.get(key, v) == v, f"{f}: sample {key} differs from another input"; J[key] = v
    assert len(n0) == 1, f"mixed sizes {sorted(n0)}"
    off = {}
    if V:
        seeds = sorted({s for _, s, _ in V}); brs = sorted({b for _, _, b in V})
        for k in sorted({k for k, _, _ in V}):
            per = [V[(k, s, 0)] - np.mean([V[(k, s, b)] for b in brs[1:]]) for s in seeds if all((k, s, b) in V for b in brs)]
            if len(per) == len(seeds): off.setdefault(k, []).extend(per)
    for (k, s), v in J.items(): off.setdefault(k, []).append(v)
    assert off, "no complete circuit in the input"
    ns = min(len(v) for v in off.values()); ks = sorted(k for k, v in off.items() if len(v) == ns)
    nk = len({k for k, _, _ in V} | {k for k, _ in J}); drop = nk - len(ks)
    return n0.pop(), sorted(W0), ks, np.array([np.mean(off[k]) for k in ks]), ns, drop
def main():
    n, Ws, ks, x, ns, drop = read(sys.argv[1:]); ks = np.array(ks)
    y = (device_offdiag(n) if n == 65 else published_offdiag(n))[ks]; ref = "device" if n == 65 else "exact"
    rho = lambda a, b: np.corrcoef(a, b)[0, 1]; snr = lambda r: 1 / np.sqrt(2 * (1 - min(r, 0.999999)))
    r = rho(x, y); rng = np.random.default_rng(7); I = rng.integers(0, len(ks), (int(os.environ.get("NBOOT", 2000)), len(ks)))
    bs = np.array([rho(x[i], y[i]) for i in I]); q = np.percentile(bs, [2.5, 16, 84, 97.5])
    print(f"{n}q W {Ws}: {len(ks)} circuits, {ns} sign samples each; reference = {ref}" + (f"; {drop} circuits left out (missing a branch or sign sample, or more samples than the others)" if drop else ""))
    print(f"  rho {r:+.4f}  (bootstrap 68% {q[1]:+.3f}..{q[2]:+.3f}, 95% {q[0]:+.3f}..{q[3]:+.3f})  SNR {snr(r):.2f}  sd ratio {x.std() / y.std():.2f}  slope {np.polyfit(y, x, 1)[0]:+.2f}")
    if n == 65:
        ds = float(os.environ.get("DEV_SNR", 3.5)); rd = 1 - 1 / (2 * ds ** 2); s = [snr(v / rd) for v in (r, q[1], q[2])]
        print(f"  assumed device SNR {ds}: rho_dev {rd:.4f}; rho/rho_dev {r / rd:+.4f}; SNR against the exact values {s[0]:.2f} (68% {s[1]:.2f}..{s[2]:.2f}); "
              f"classical closer to the exact values than the device iff rho > rho_dev^2 = {rd ** 2:.4f}")
if __name__ == "__main__": main()
