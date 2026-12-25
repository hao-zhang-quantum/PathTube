#!/usr/bin/env python3
"""rho_obs of a 65-qubit worldline run against the processor, with its bootstrap interval over circuits.

Input: one or more value files or run directories (OUT/n*/values_U.tsv of run_fast.sh or run_node.sh, or the files in reference/), rows
n W k seed branch F R U se X pairs seconds neg signs kept. Per (circuit k, sign seed): C4_off = U(branch 0) - mean of U(branches 1..NSAMP)
(no insertion minus the Pauli-inserted branches, as in the experiment); per circuit the mean over the seeds; only circuits holding every
seed and branch read. rho_obs = Pearson coefficient with the processor's C4_off (Google's fig4a values, google_circ.device_offdiag);
interval: bootstrap over circuits, 2000 resamples, numpy default_rng(7), 16th to 84th percentile (68%) and 2.5th to 97.5th (95%).
For independent errors rho_obs = rho_c rho_dev with rho = 1 - 1/(2 SNR^2); the script prints the SNR of the classical values implied for
a processor of SNR 3 and 2.5.
--compare FILE: per-value agreement with another value file (for example the published one) on the values both hold.

usage: python readout.py VALUES... [--expect 0.9096 [--tol 5e-4]] [--compare reference/m35_published_values.tsv]      env: GCACHE"""
import argparse, glob, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "rc", "units"))


def read(paths):
    V, heads = {}, set()
    for p in paths:
        for f in (sorted(glob.glob(os.path.join(p, "n*", "values_U.tsv"))) if os.path.isdir(p) else [p]):
            for l in open(f):
                if l.startswith(("# tw_dist", "# wl_fast")): heads.add(l.split(" SEED0=")[0]); continue
                if l.startswith("#") or not l.strip(): continue
                c = l.rstrip("\n").split("\t"); key = (int(c[2]), int(c[3]), int(c[4])); u = float(c[7])
                if key in V and V[key] != u: sys.exit(f"value {key} differs between files: {V[key]} and {u}")
                V[key] = u
    if len(heads) > 1: sys.exit("the files come from runs with different settings:\n" + "\n".join(sorted(heads)))
    return V, heads


def offdiag(V):
    seeds = sorted({s for _, s, _ in V}); nb = max(b for _, _, b in V) + 1
    full = [k for k in sorted({k for k, _, _ in V}) if all((k, s, b) in V for s in seeds for b in range(nb))]
    return {k: np.mean([V[(k, s, 0)] - np.mean([V[(k, s, b)] for b in range(1, nb)]) for s in seeds]) for k in full}, seeds, nb


def compare(V, path):
    """per-value agreement with another value file, on the values both hold"""
    ref, _ = read([path]); common = sorted(set(V) & set(ref))
    if not common: sys.exit(f"no common values with {path}")
    u, v = np.array([V[k] for k in common]), np.array([ref[k] for k in common]); d = u - v
    print(f"compare with {path}: {len(common)} common values, rms difference {np.sqrt(np.mean(d ** 2)):.2e}, max {np.abs(d).max():.2e}, "
          f"rms of the values {np.sqrt(np.mean(v ** 2)):.2e}" + (f", correlation {np.corrcoef(u, v)[0, 1]:.4f}" if len(common) > 2 else ""))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("values", nargs="+"); ap.add_argument("--expect", type=float)
    ap.add_argument("--tol", type=float, default=5e-4, help="allowed |rho_obs - expect| (5e-4 for the published file; a rerun on other GPUs needs about 0.02)")
    ap.add_argument("--compare"); a = ap.parse_args()
    from google_circ import device_offdiag
    V, heads = read(a.values); off, seeds, nb = offdiag(V); ks = sorted(off)
    if len(ks) < 3:                                        # too few circuits for a correlation: only the comparison
        print(f"{len(V)} values, {len(ks)} complete circuits (rho_obs needs at least 3)")
        if a.compare: compare(V, a.compare)
        sys.exit(0 if a.compare and a.expect is None else 1)
    Y = np.array(device_offdiag(65)); x = np.array([off[k] for k in ks]); y = Y[ks]
    cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]); r = cor(x, y)
    rng = np.random.default_rng(7); bs = [rng.integers(0, len(ks), len(ks)) for _ in range(2000)]
    q = np.percentile([cor(x[i], y[i]) for i in bs], [16, 84, 2.5, 97.5])
    print(f"{len(V)} values; {len(ks)} complete circuits, sign seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}), {nb} branches")
    for h in heads: print("settings:", h[2:].split(" KEPT=")[0])
    print(f"rho_obs = {r:.4f}   68% {q[0]:.3f} to {q[1]:.3f}   95% {q[2]:.3f} to {q[3]:.3f}")
    for sp in (3.0, 2.5):
        rd = 1 - 1 / (2 * sp ** 2); rc = r / rd
        print(f"  processor SNR {sp:g} -> classical SNR {1 / np.sqrt(2 * (1 - rc)):.2f}" if rc < 1 else f"  processor SNR {sp:g}: rho_obs above rho_dev")
    print(f"  tie (classical and processor equally close): processor SNR {1 / np.sqrt(2 * (1 - np.sqrt(r))):.2f}")
    if a.compare: compare(V, a.compare)
    if a.expect is not None:
        ok = abs(r - a.expect) <= a.tol; print(f"expected {a.expect} +- {a.tol:g}: {'OK' if ok else 'DIFFERENT'}"); sys.exit(0 if ok else 1)


if __name__ == "__main__": main()
