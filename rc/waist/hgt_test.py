#!/usr/bin/env python3
"""CPU check of the generalized cut (gate W1 of tests/run_gates.sh): the staircase-cut chain of hgt.Dense against the dense circuit
(google_circ.c4_exact) on worldline-frame circuits, for the flat cut at the insertion moment d, flat cuts at other moments, and the
planned cuts with and without labels; branches: no insertion and two Pauli pairs. Passes if every difference is below 1e-10.
usage: python hgt_test.py n k W [seed]      (env GZIP or GCACHE; rc/units, rc/trunc, rc/waist on PYTHONPATH)"""
import sys, time, numpy as np
from google_circ import load, c4_exact
from trunc21 import pauli_pairs
from wl21 import Trunc
from wlc21 import wl_circuit, wl_pauli
from hgt import Cut, Dense, plan, flat_tau, consistent
n, k, W = (int(x) for x in sys.argv[1:4]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 5
C = load(n, k); T = Trunc(C, W, seed if W < n else None); Cw = wl_circuit(T); d, L = Cw["d"], len(Cw["moments"]); worst = 0.0
br = [(None, None)] + [(wl_pauli(T, a), wl_pauli(T, b)) for a, b in pauli_pairs(n, k, 2)]
ex = [c4_exact(Cw, P1, P2) for P1, P2 in br]
cuts = [("flat d", flat_tau(Cw, d))] + [(f"flat {t}", flat_tau(Cw, t)) for t in (d - 3, d + 1, d + 3) if 0 < t < L and consistent(Cw, flat_tau(Cw, t))]
for t in range(d - (d % 2) - 2, min(L - 2, d + 7), 2):
    cuts += [(f"plan {t} no labels", plan(Cw, t, False)), (f"plan {t}", plan(Cw, t))]
for name, tau in cuts:
    K = Cut(Cw, tau); s = K.sizes(); t0 = time.time(); D = Dense(Cw, tau); df = [abs(D.c4(P1, P2) - e) for (P1, P2), e in zip(br, ex)]; worst = max(worst, max(df))
    print(f"HT1 {n}q k {k} W {W} {name:18s}: Lo {s['kL']:2d} Hi {s['kH']:2d} (mid {s['nm']}, a {s['na']}, c {s['nc']}; labels {s['labels']}, frozen {s['frozen']})  "
          f"|C4 - dense circuit| {df[0]:.1e} {df[1]:.1e} {df[2]:.1e}   {time.time() - t0:.1f} s", flush=True)
print(f"@@HT1_{'DONE' if worst < 1e-10 else 'FAILED'}@@ worst {worst:.1e}; dense circuit values {[round(e, 6) for e in ex]}")
