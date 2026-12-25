#!/usr/bin/env python3
"""Kept set, cut layer and kept fraction for the 65-qubit worldline run at any W >= 32.

Kept set (the rule of the paper, Methods): start from B32, the 32 worldlines that spend the most layers inside the light cones of the
measured and butterfly operators after the screening of the paper, then add one worldline at a time, the one whose starting qubit leaves
the fewest two-qubit gates across the boundary of the starting qubits of the set (ties: lowest index). From B32 this gives
W33 +18, W34 +40, W35 +8 (the published set), W36 +58, W37 +63, ...  The two-qubit gate layout is the same in all 50 circuits.

The two-qubit gate layout, and so every block size below, is the same in all 50 circuits (checked for W35 and W37 at T = 22..26).

Cut layer: the waist engine splits the kept circuit at an even layer T into two blocks of 2^kL and 2^kH amplitudes. A block of 2^k
complex64 amplitudes takes 8 * 2^k bytes, and one GPU holds about MEM_FACTOR of them at the peak (2.5, from the published runs on
A100 80 GB: W35 at T = 26 has kL = 31 and fits; W36 at T = 26 has kL = 32 and ran out of memory). The planner takes the largest even
T <= TCUT_MAX whose largest block fits; lowering T moves worldlines to the other block and shrinks the largest one (W35..W37 at T = 22:
27/30, 28/30, 29/30). The cut changes how the estimator is built, not its expectation value.

Kept fraction: F = 0.062 is the published W35 setting. For a value of equal noise at another W, the per-value noise of the two-copy
estimator follows sigma = 0.82 (0.785 / F)^2 / sqrt(2^W) (measured on these circuits), so F = 0.785 sqrt(0.82 / (sigma 2^(W/2))).
The number of kept amplitudes F 2^W sets the memory of the waist and the time.

usage: python plan_cut.py [--W 35 | --kept 8,9,...] [--tmax 26] [--mem 80] [--factor 2.5] [--sigma 0.002] [--circuit 0] [--env]
       --env prints KEPT_PLAN, TCUT_PLAN and F_EQUAL as shell assignments (used by run_node.sh).   env: GCACHE (see fetch_data.sh)"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); RC = os.path.join(HERE, "..", "..", "rc")
for d in ("units", "trunc", "waist"): sys.path.insert(0, os.path.join(RC, d))
B32 = [9, 10, 16, 17, 19, 20, 21, 22, 26, 27, 28, 29, 30, 31, 36, 37, 38, 39, 45, 46, 47, 48, 49, 53, 54, 55, 56, 57, 59, 60, 61, 64]
M35 = [8, 9, 10, 16, 17, 18, 19, 20, 21, 22, 26, 27, 28, 29, 30, 31, 36, 37, 38, 39, 40, 45, 46, 47, 48, 49, 53, 54, 55, 56, 57, 59, 60, 61, 64]


def grow(C, W):
    """the paper's rule: from B32 add the worldline whose starting qubit leaves the fewest two-qubit gates across the boundary"""
    if W < len(B32): sys.exit(f"W = {W}: the rule grows from B32 (W >= 32); give a smaller set with --kept")
    g = [(o[2], o[3]) for m in C["moments"] for o in m if o[0] == "2q"]
    cut = lambda K: sum(1 for a, b in g if (a in K) != (b in K))
    K = set(B32)
    while len(K) < W: K.add(min((cut(K | {j}), j) for j in range(C["n"]) if j not in K)[1])
    return sorted(K)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--W", type=int, default=int(os.environ.get("W", 35))); ap.add_argument("--kept", default=os.environ.get("KEPT", ""))
    ap.add_argument("--tmax", type=int, default=int(os.environ.get("TCUT_MAX", 26))); ap.add_argument("--mem", type=float, default=float(os.environ.get("GPU_MEM_GB", 80)))
    ap.add_argument("--factor", type=float, default=2.5); ap.add_argument("--sigma", type=float, default=0.002)
    ap.add_argument("--circuit", type=int, default=0); ap.add_argument("--env", action="store_true")
    a = ap.parse_args()
    from google_circ import load
    from wl21 import Trunc
    from wlc21 import wl_circuit
    from hgt import plan, Cut
    C = load(65, a.circuit)
    K = sorted(int(x) for x in a.kept.split(",")) if a.kept else grow(C, a.W); W = len(K)
    Cw = wl_circuit(Trunc(C, W, 1000, K=K, gsign=True))                # the block structure does not depend on the sign seed
    need = lambda k: a.factor * 8 * 2 ** k / 1e9
    rows, pick = [], None
    for T in range(a.tmax - a.tmax % 2, 1, -2):
        s = Cut(Cw, plan(Cw, T)).sizes(); k = max(s["kL"], s["kH"]); rows.append((T, s["kL"], s["kH"], need(k)))
        if pick is None and need(k) <= a.mem: pick = T
        if pick is not None and T <= pick - 4: break
    f_eq = 0.785 * (0.82 / (a.sigma * 2 ** (W / 2))) ** 0.5
    if a.env:
        if pick is None: print(f"plan_cut: no even T <= {a.tmax} fits {a.mem} GB", file=sys.stderr)
        print(f"KEPT_PLAN={','.join(map(str, K))}\nTCUT_PLAN={pick if pick is not None else ""}\nF_EQUAL={f_eq:.4f}"); return
    print(f"W = {W}; kept {','.join(map(str, K))}" + ("  (the published set)" if K == M35 else ""))
    print(f"GPU memory {a.mem:g} GB, peak about {a.factor:g} blocks of the largest size (complex64; calibrated on A100 80 GB with 4 ranks"
          f" per value, untested elsewhere)")
    for T, kL, kH, g in rows: print(f"  T = {T:2d}: blocks 2^{kL} / 2^{kH}, peak about {g:6.1f} GB" + ("   <- chosen" if T == pick else ""))
    print(f"TCUT = {pick}" if pick is not None else f"no even T <= {a.tmax} fits; lower --tmax or use larger GPUs")
    print(f"F for equal noise sigma = {a.sigma:g} per value: {f_eq:.4f}  (kept amplitudes per waist F 2^W = {f_eq * 2 ** W:.2e});"
          f" the published W35 uses F = 0.062 ({0.062 * 2 ** 35:.2e})")


if __name__ == "__main__": main()
