"""Test of wl_fast.py on the CPU: the compiled sequence against the plain one, gate by gate in the order of wl21.c4_wl.
65-qubit circuits with 20 kept worldlines (a set on which both operators act, so that the values are not trivially 1), complex128;
branch 0 and one Pauli pair, K = 4 and 5; margin 1e-12.  usage: python test_wl_fast.py [circuit ...]     env: GCACHE, PYTHONPATH"""
import sys, numpy as np
from google_circ import load, PX, PY, PZ
from trunc21 import pauli_pairs
from wl21 import Trunc
from wl_fast import value_cpu
KEPT = [9, 10, 16, 17, 18, 19, 20, 22, 26, 27, 28, 29, 36, 37, 38, 46, 47, 54, 55, 56]


def apply(v, W, op, adjoint=False):
    G = op[1].conj().T if adjoint else op[1]; axes = [W - 1 - q for q in op[2:]]; m = len(axes)
    t = np.moveaxis(v.reshape([2] * W), axes, range(m)); shape = t.shape
    return np.moveaxis((G @ t.reshape(1 << m, -1)).reshape(shape), range(m), axes).reshape(-1)


def plain(T, P1, P2):
    W = T.W; v = np.zeros(1 << W, complex); v[0] = 1; X = [("1q", PX, i) for i in T.xbits]
    for echo, P in enumerate((P1, P2)):
        if echo: v = apply(v, W, ("1q", PZ, T.zbit))
        paulis = [("1q", (PX, PY, PZ)[p - 1], i) for i, p in T.pauli_bits(P)]
        for ops, adjoint in ((T.lo, 0), (paulis, 0), (T.hi, 0), (X, 0), (T.hi, 1), (paulis, 0), (T.lo, 1)):
            for o in (reversed(ops) if adjoint else ops): v = apply(v, W, o, adjoint)
    p = abs(v) ** 2; return float((p * (1 - 2 * ((np.arange(1 << W) >> T.zbit) & 1))).sum())


worst = 0.0
for k in [int(x) for x in sys.argv[1:]] or [0, 7]:
    T = Trunc(load(65, k), len(KEPT), 1000 + k, K=KEPT, gsign=True)
    for branch, (P1, P2) in enumerate([(None, None)] + pauli_pairs(65, k, 1)):
        r = plain(T, P1, P2); d = [abs(value_cpu(T, P1, P2, K) - r) for K in (4, 5)]; worst = max([worst] + d)
        assert abs(r) < 0.9, "trivial value: the test would prove nothing"
        print(f"circuit {k} branch {branch}: C4 = {r:+.10f}, difference {d[0]:.1e} (K = 4), {d[1]:.1e} (K = 5)", flush=True)
print("wl_fast", "PASS" if worst < 1e-12 else "FAIL", f"worst {worst:.1e}, margin 1e-12"); sys.exit(worst >= 1e-12)
