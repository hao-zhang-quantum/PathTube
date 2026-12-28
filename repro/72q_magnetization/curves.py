#!/usr/bin/env python3
"""The staggered magnetization of the 5x5 and 6x6 quenches (50 and 72 qubits, Fig. 3 of the paper) from windows of the lattice.

Exact curves: exactly evolved windows with sides of up to four sites, and at U = 4J also those of 4 x 5 (lc/exact/exact_window.cpp).
PathTube curves: the same expansion with every window evolved by PathTube, sides of up to four sites.
Prints how far the two differ, how much the largest windows change the exact sum, and the same change on the 4x4 lattice at U = 8J,
where the exact result is known. Reads the tables in reference/ and takes seconds; needs numpy and scipy.
usage: python repro/72q_magnetization/curves.py [--out DIR]     writes curves_U{4,8}_{5x5,6x6}.tsv to DIR; exit 0 iff the values
                                                               below hold (CHECKS)"""
import os, sys, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from lc.clusters import canon
from lc.expansion import lc, ORDERS
from lc.readers import ExactWindows

LARGEST = {4: "<=4x5", 8: "<=4x4"}               # the largest windows of the exact curves, and the sum without them
SMALLER = {4: "4x4+5w15", 8: "<=4x4,ab<=12"}
CHECKS = {"PathTube - exact, U = 8J": 0.0020, "PathTube - exact, U = 4J": 0.030, "largest windows": 0.0050, "largest window of 4x4": 5e-4}


def exact_windows(U):
    """{class: {t: m per site}}"""
    ex = ExactWindows(U, [os.path.join(HERE, "reference", "exact_windows_U{U}.tsv")])
    return {canon(r): ex.per_site(r, r[0], r[1]) for r in ex.runs()}


def pathtube_windows(U):
    W = {}
    for a, b, h, t, m in np.loadtxt(os.path.join(HERE, "reference", f"pathtube_windows_U{U}.tsv")):
        W.setdefault(canon((int(a), int(b), int(h))), {})[round(float(t), 4)] = float(m)
    return W


def curve(windows, L, order):
    t, m, _ = lc(windows, L, L, ORDERS[order])
    return dict(zip(t, m))


def largest_difference(a, b):
    return max(abs(a[t] - b[t]) for t in set(a) & set(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("--out"); out = ap.parse_args().out
    if out: os.makedirs(out, exist_ok=True)
    ok = True

    def report(what, value, limit):
        nonlocal ok; good = value <= limit; ok &= good
        print(f"  {what:<62s} {value:.5f}  (at most {limit:g}: {'pass' if good else 'FAIL'})")
    for U in (8, 4):
        E, P = exact_windows(U), pathtube_windows(U); print(f"U = {U}J")
        for L in (5, 6):
            exact, smaller, tube = curve(E, L, LARGEST[U]), curve(E, L, SMALLER[U]), curve(P, L, "<=4x4")
            report(f"{L}x{L}: PathTube against the exact curve", largest_difference(tube, exact), CHECKS[f"PathTube - exact, U = {U}J"])
            report(f"{L}x{L}: change of the exact curve by its largest windows", largest_difference(exact, smaller), CHECKS["largest windows"])
            if out:
                with open(os.path.join(out, f"curves_U{U}_{L}x{L}.tsv"), "w") as f:
                    f.write(f"# staggered magnetization per site, {L}x{L}, U = {U}J, Neel state with a hole at the center\n")
                    f.write("# t (1/J)\texact\tPathTube\n")
                    for t in sorted(exact): f.write(f"{t:.2f}\t{exact[t]:.6f}\t{f'{tube[t]:.6f}' if t in tube else 'nan'}\n")
        if U == 8:
            change = largest_difference(curve(E, 4, "<=4x4"), curve(E, 4, "<=4x4,ab<=12"))
            report("4x4: change of the exact result by its largest window", change, CHECKS["largest window of 4x4"])
    return 0 if ok else 1


if __name__ == "__main__": sys.exit(main())
