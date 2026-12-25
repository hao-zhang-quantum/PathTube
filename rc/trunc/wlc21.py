#!/usr/bin/env python3
"""The rule-D truncated circuit written as an ordinary circuit dict (the layout of google_circ) in the worldline frame, so that any engine
that takes a circuit dict can run it; this is how the waist engines (rc/waist) receive a truncated circuit.
In the worldline frame nothing moves: qubit i of the new circuit is kept worldline K[i] for the whole circuit. Per original moment:
a single-qubit gate on a kept worldline stays; a two-qubit gate between two kept worldlines becomes the diagonal gate diag(D)
(the SWAP is the relabelling); a cut gate becomes the diagonal single-qubit gate (local phase) x exp(i J s z) on its kept worldline.
Gates on dropped worldlines are gone (they cancel in every echo). Moment indices are kept, so the insertion moment d is unchanged.
wl_circuit(T) -> circuit dict (T = wl21.Trunc); wl_pauli(T, P) -> the Pauli string on the new qubits (dropped part removed).
usage: python wlc21.py n "W1 W2 ..."     block sizes of a flat cut at d and light-cone sizes for each W (circuit 0; CPU; env GZIP or GCACHE)"""
import numpy as np
from wl21 import Trunc, swap_diag, split_D, Z

def wl_circuit(T):
    C, ix = T.C, T.ix; mom = []; c = 0
    for m, row in zip(C["moments"], T.trace):
        ops = []
        for o, w in zip(m, row):
            if o[0] == "1q":
                if w[0] in ix: ops.append(("1q", o[1], ix[w[0]]))
                continue
            ka, kb = w[0] in ix, w[1] in ix
            if ka and kb: ops.append(("2q", np.diag(swap_diag(o[1]).ravel()), ix[w[0]], ix[w[1]]))
            elif ka or kb:
                la, lb, J, _ = split_D(o[1]); s = T.s[c]; c += 1; i, l = (ix[w[0]], la) if ka else (ix[w[1]], lb)
                ops.append(("1q", np.diag(l * np.exp(1j * J * s * Z)), i))
        mom.append(ops)
    assert c == len(T.s)
    return dict(n=T.W, moments=mom, bf=list(T.xbits), qm=T.zbit, d=C["d"], depth=C.get("depth"))

def wl_pauli(T, P):
    if P is None: return None
    out = np.zeros(T.W, dtype=int)
    for i, p in T.pauli_bits(P): out[i] = p
    return out

def reach(Cw):
    """light cones of the circuit dict through its two-qubit gates: lo = reached forward from qm through moments 0..d-1,
    hi = reached backward from bf through moments L-1..d"""
    d, L = Cw["d"], len(Cw["moments"]); lo = {Cw["qm"]}
    for m in Cw["moments"][:d]:
        for o in m:
            if o[0] == "2q" and (o[2] in lo or o[3] in lo): lo |= {o[2], o[3]}
    hi = set(Cw["bf"])
    for m in reversed(Cw["moments"][d:]):
        for o in m:
            if o[0] == "2q" and (o[2] in hi or o[3] in hi): hi |= {o[2], o[3]}
    return lo, hi

def support(Cw):
    d = Cw["d"]; sup = lambda ms: {q for m in ms for o in m for q in o[2:]}
    return sup(Cw["moments"][:d]) | {Cw["qm"]}, sup(Cw["moments"][d:]) | set(Cw["bf"])

if __name__ == "__main__":
    import sys
    from google_circ import load
    n = int(sys.argv[1])
    print("n   W  cut | support split: Lo Hi mid a c | reach cones at d: Lo Hi | in support but not reached: lo-half hi-half | untouched in a half")
    for W in [int(x) for x in sys.argv[2].split()]:
        T = Trunc(load(n, 0), W, 1000); Cw = wl_circuit(T); slo, shi = support(Cw); rlo, rhi = reach(Cw)
        print(f"{n} {W:3d} {T.cut:3d} |  {len(slo):2d} {len(shi):2d} {len(slo & shi):2d} {len(slo - shi):2d} {len(shi - slo):2d}  |  {len(rlo):2d} {len(rhi):2d}  |  {len(slo - rlo):2d} {len(shi - rhi):2d}  | "
              f"{T.W - len(slo | shi)}")
