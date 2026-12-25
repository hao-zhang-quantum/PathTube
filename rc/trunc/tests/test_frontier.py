#!/usr/bin/env python3
"""CPU gate F1 of run_gates.sh: the frontier rule (rc/trunc/frontier.py). One line per check, parsed by waist/tests/check_gates.py:
  WL <name>: identical True|False          WL <name>: max |diff| <x> over <n> values
  F1  on stored 65-qubit screens (frontier_a9.json, a screening chain called A9 in the output): shrink of the final W24 set by its last
      reverse screen gives the W22 start (minus 61 and 10); the step on that start's screen ends as converged; the step on the last W24
      screen ends as a cycle (it proposes a set that was already a base)
  F2  synthetic screens: shrink removes the planted least important pair; step moves, converges and detects a two-cycle
  F3  connectivity on 18-qubit circuits (GZIP): the residence set is disconnected at W6 and connected at W8 on circuits 0-7
  F7  the cluster correction on a stored 27-qubit W18 run (cc_27q18.json) equals the output of the original analysis script (read_cc.py, not
      in this package) stored in the fixture (value per circuit, g, w; to 1e-12), and raises the SNR against the exact values from 1.81
      to 1.90 (GZIP)
usage: python test_frontier.py RC      (RC = the rc directory; env GZIP, without it F3 and the SNR check are skipped)"""
import sys, os, json, numpy as np
rc = sys.argv[1]; sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc")]
import frontier as fr
def line(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape and a.size > 0
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)
F = json.load(open(os.path.join(rc, "trunc", "tests", "frontier_a9.json"))); n, must = F["n"], F["must"]
s24, s22 = F["screens"]["24r3"], F["screens"]["22r1"]
K22, gone = fr.shrink(F["W24_final"], s24["reverse"], must)
line("F1 shrink of A9's final W24 set gives A9's W22 start", K22 == sorted(F["W22_start"]) and sorted(gone) == [10, 61])
new, why, r = fr.step(F["W22_start"], s22["forward"], s22["reverse"], must, n, [F["W22_start"]])
line("F1 step on the W22 start screen: converged", new is None and why == "converged" and sorted(F["W22_start"]) == sorted(F["W22_final"]))
new, why, r = fr.step(F["W24_final"], s24["forward"], s24["reverse"], must, n, F["W24_bases"])
line("F1 step on the last W24 screen: cycle (the proposed set was a base)", new is None and why == "cycle")
rng = np.random.default_rng(3); base = rng.normal(0, 0.03, 16); K = list(range(10)); mst = [0, 1]; N = 16
rv = {"base": base, **{f"wl{i}": base + rng.normal(0, 1e-4 if i in (5, 7) else 0.01, 16) for i in range(2, 10)}}
K2, gone = fr.shrink(K, rv, mst); line("F2 shrink removes the planted least important pair", sorted(gone) == [5, 7] and len(K2) == 8)
fw = {"base": base, **{f"wl{j}": base + rng.normal(0, 0.05 if j == 12 else 0.0005, 16) for j in range(10, N)}}
rvs = {"base": base, **{f"wl{i}": base + rng.normal(0, 1e-4 if i == 3 else 0.01, 16) for i in range(2, 10)}}
new, why, r = fr.step(K, fw, rvs, mst, N, [K]); line("F2 step moves (+12 -3)", why == "moved" and r["added"] == [12] and r["removed"] == [3])
fw0 = {"base": base, **{f"wl{j}": base + rng.normal(0, 0.0005, 16) for j in range(10, N)}}
new, why, r = fr.step(K, fw0, rvs, mst, N, [K]); line("F2 step on a flat forward screen converges", new is None and why == "converged")
Kb = sorted(set(K) - {3} | {12}); new, why, r = fr.step(K, fw, rvs, mst, N, [Kb, K]); line("F2 a proposed set that was a base is a cycle", new is None and why == "cycle")
C7 = json.load(open(os.path.join(rc, "trunc", "tests", "cc_27q18.json"))); cc = fr.cluster_correction(C7["off0"], C7["offj"])
R = C7["read_cc"]; line("F7 the fixture reference comes from read_cc.py 727c768f and has 50 circuits", R["md5"].startswith("727c768f") and len(R["value"]) == 50)
diff("F7 cluster correction vs read_cc.py on the stored 27q W18 cell (value per circuit, F0, g, w)", list(cc["value"]) + list(cc["F0"]) + [cc["g"], cc["w"]], R["value"] + R["F0"] + [R["g"], R["w"]])
if os.environ.get("GZIP"):
    from google_circ import load
    from wl21 import Trunc
    c6 = [fr.connected(load(18, k), Trunc(load(18, k), 6, 0).K) for k in range(8)]; c8 = [fr.connected(load(18, k), Trunc(load(18, k), 8, 0).K) for k in range(8)]
    line("F3 18q residence W6 disconnected on circuits 0-7", not any(c6)); line("F3 18q residence W8 connected on circuits 0-7", all(c8))
    from google_circ import published_offdiag
    E = published_offdiag(27)[:50]; snr = lambda r: 1 / np.sqrt(2 * (1 - r)); r0, r1 = np.corrcoef(cc["F0"], E)[0, 1], np.corrcoef(cc["value"], E)[0, 1]
    line("F7 against the exact 27q values: SNR 1.81 -> 1.90 (2 decimals, as read_cc.py)", (round(snr(r0), 2), round(snr(r1), 2)) == (1.81, 1.90))
else: print("SKIP F3 (GZIP not set)", flush=True)
print("@@GATE_DONE@@", flush=True)
