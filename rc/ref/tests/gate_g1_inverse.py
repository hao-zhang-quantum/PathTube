#!/usr/bin/env python3
"""G1 (independent axis: Google's own inverse gates). The circuit files also contain U^dag as Google wrote it (moments
2*depth+1 .. 4*depth, with their own parameters). Our gate formulas (rc_circuits.phx, pfsim) applied to those parameters must give the
adjoint of the forward gate on the same qubits: two-qubit gates exactly, single-qubit gates up to a global phase.
Also: echo 2 repeats U moment by moment, moment 2*depth is X on the butterfly, moment 4*depth+1 is Z on the measured qubit.
Negative control: the same comparison without the adjoint must fail."""
import sys, os, json, zipfile, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rc_circuits import ZIP, D4C, DEPTH, phx, pfsim
def mat(o):
    g = o["gate"]
    if g["cirq_type"] == "PhasedXPowGate": return phx(g["phase_exponent"], g["exponent"])
    return pfsim(g["theta"], g["zeta"], g["chi"], g["gamma"], g["phi"])
def key(o): return tuple((q["row"], q["col"]) for q in o.get("qubits", [o.get("qubit")]))
def dev(A, B, one):                                                  # distance; single-qubit: up to a global phase
    if not one: return float(np.max(np.abs(A - B)))
    ph = np.trace(B.conj().T @ A); ph = ph / abs(ph) if abs(ph) > 0 else 1; return float(np.max(np.abs(A - ph * B)))
z = zipfile.ZipFile(ZIP); worst = 0.0; worst_neg = np.inf; n_g = 0
for nq in (18, 23):
    depth = DEPTH[nq]; L = 2 * depth
    for k in range(5):
        M = json.loads(z.read(f"{D4C}/circuits_{depth}/circuit_{k}.pkl"))["moments"]
        assert [o["pauli"]["cirq_type"] for o in M[L]["operations"]] == ["_PauliX"] * len(M[L]["operations"])
        assert M[2 * L + 1]["operations"][0]["pauli"]["cirq_type"] == "_PauliZ"
        assert key(M[2 * L + 1]["operations"][0]) == key(M[-1]["operations"][0]), "Z not on the measured qubit"
        for i in range(L):
            fw = {key(o): o for o in M[i]["operations"]}; bw = {key(o): o for o in M[2 * L - i]["operations"]}
            e2 = {key(o): o for o in M[2 * L + 2 + i]["operations"]}
            assert set(fw) == set(bw) == set(e2), f"{nq}q circuit {k} moment {i}: qubit sets differ"
            for q, o in fw.items():
                A = mat(o); one = A.shape[0] == 2; n_g += 1
                worst = max(worst, dev(mat(bw[q]), A.conj().T, one), dev(mat(e2[q]), A, False))
                if not one or abs(o["gate"]["exponent"] % 2) > 1e-9: worst_neg = min(worst_neg, dev(mat(bw[q]), A, one))
print(f"NUM G1_gates_checked {n_g}"); print(f"NUM G1_max_dev {worst:.17g}"); print(f"NUM G1_negative_min_dev {worst_neg:.17g}")
ok = worst < 1e-12 and worst_neg > 1e-3
print(f"GATE G1 {'PASS' if ok else 'FAIL'}: Google's U^dag = adjoint of our U to {worst:.1e} over {n_g} gates (18q, 23q, 5 circuits each); without the adjoint min deviation {worst_neg:.2f}")
sys.exit(0 if ok else 1)
