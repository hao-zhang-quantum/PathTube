#!/usr/bin/env python3
"""The signal-to-noise ratio (SNR) of PathTube implied by its agreement with the 65-qubit processor (Fig. 5(a) of the paper), from value files.

rho_obs is the Pearson coefficient between PathTube and the processor over the circuits. If their errors are independent of each other and of
the exact values, rho_obs = rho_c rho_dev, and each coefficient with the exact values is rho = 1 - 1/(2 SNR^2). For an assumed SNR of the
processor this gives the SNR of PathTube. Curves: processor SNR 3 (solid) and 2.5 (dashed). Dots: the measured rho_obs. Band: its 68%
bootstrap interval over circuits (as in readout.py).

usage: python plot_snr.py VALUES... --out snr.png        env: GCACHE (the processor's values)       needs matplotlib"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from readout import read, offdiag                           # also puts rc/units on the path

BLUE, GREY, INK = "#1F77E8", "#8A8F98", "#1B1F27"
rho_of = lambda snr: 1 - 1 / (2 * snr ** 2)
snr_of = lambda rho: 1 / np.sqrt(2 * (1 - rho))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("values", nargs="+"); ap.add_argument("--out", default="snr.png")
    a = ap.parse_args()
    from google_circ import device_offdiag
    V, _ = read(a.values); off, seeds, _ = offdiag(V); ks = sorted(off); W = len(open_kept(a.values[0]))
    x, y = np.array([off[k] for k in ks]), np.array(device_offdiag(65))[ks]; cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]); r = cor(x, y)
    rng = np.random.default_rng(7); lo, hi = np.percentile([cor(x[i], y[i]) for i in (rng.integers(0, len(ks), len(ks)) for _ in range(2000))], [16, 84])

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "axes.linewidth": .8,
                         "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(4.6, 3.6)); ax.axvspan(lo, hi, color=BLUE, alpha=.12, lw=0); ax.axvline(r, color=BLUE, lw=.9, ls=(0, (2, 1.5)))
    for snr, ls, size in ((3.0, "-", 8), (2.5, (0, (4, 1.6)), 7)):
        rd = rho_of(snr); g = np.linspace(.85, rd - 1e-4, 600); ax.plot(g, snr_of(g / rd), color=GREY, lw=1.6, ls=ls, label=f"processor SNR {snr:g}")
        if snr == 3.0: b = (g >= lo) & (g <= hi); ax.plot(g[b], snr_of(g[b] / rd), color=BLUE, lw=3.4, solid_capstyle="butt")
        if r < rd:
            s = snr_of(r / rd); ax.plot([r], [s], "o", ms=size, color=BLUE if snr == 3.0 else GREY, mec="white", mew=.8, zorder=5)
            ax.annotate(f"{s:.1f}", (r, s), xytext=(-8, 4), textcoords="offset points", ha="right", fontsize=11, fontweight="bold", color=BLUE if snr == 3.0 else INK)
    ax.set_xlim(.85, .95); ax.set_ylim(1, 8.2); ax.minorticks_on(); ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlabel(r"correlation with the processor, $\rho_{\rm obs}$"); ax.set_ylabel("estimated SNR of PathTube")
    ax.set_title(f"65 qubits, {len(ks)} circuits, {W} kept worldlines", fontsize=9); ax.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="#C9CDD3", fontsize=8.5)
    fig.tight_layout(); fig.savefig(a.out, dpi=250, facecolor="white"); print(f"rho_obs {r:.4f}, 68% {lo:.3f} to {hi:.3f}; {len(seeds)} sign tables; SNR {snr_of(r / rho_of(3)):.2f} for a processor of SNR 3; wrote {a.out}")


def open_kept(path):
    """the kept worldlines, from the last column of the first row of a value file or a run directory"""
    import glob
    f = sorted(glob.glob(os.path.join(path, "n*", "values_U.tsv")))[0] if os.path.isdir(path) else path
    return next(l for l in open(f) if l.strip() and l[0] != "#").rstrip("\n").split("\t")[-1].split(",")


if __name__ == "__main__": main()
