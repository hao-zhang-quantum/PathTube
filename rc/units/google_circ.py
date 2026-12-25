#!/usr/bin/env python3
"""Google's published OTOC^(2) circuits (Zenodo 15640503) as plain gate lists, the echo protocol and its dense exact evaluation. Used by rc/units,
rc/trunc and rc/waist. The cirq-JSON circuits of fig4c (18, 23, 27, 31, 36 qubits) are read from the archive OTOC2_circuits.zip ($GZIP);
the 40-qubit (fig3e) and 65-qubit (fig4a) sets are pickled in the archive and are read from the JSON cache $GCACHE written by
google_pickle.py (restricted unpickling, nothing executed).
  load(n, k)           circuit k: n, moments, butterfly qubits bf, measured qubit qm, insertion moment d
  published_offdiag(n) exact off-diagonal values (n <= 40);   device_offdiag(65) the processor's values
Gate matrices (cirq conventions, global phases dropped where irrelevant):
  PhasedXPowGate(p, t) = Z^p X^t Z^-p,  X^t = e^{i pi t/2} [[cos(pi t/2), -i sin(pi t/2)], [-i sin, cos]],  Z^p = diag(1, e^{i pi p})
  PhasedFSimGate(theta, zeta, chi, gamma, phi), basis |q0 q1> with q0 (first listed) the higher bit:
     [[1,0,0,0], [0, e^{-i(g+z)} c, -i e^{-i(g-x)} s, 0], [0, -i e^{-i(g+x)} s, e^{-i(g-z)} c, 0], [0,0,0, e^{-i(2g+phi)}]]
  (c = cos theta, s = sin theta, g = gamma, z = zeta, x = chi)
Protocol: U = first 2*depth moments; butterfly X on the qubits of moment 2*depth; measured qubit m = qubit of the last moment.
One sample = two random Pauli strings s1, s2; echo e (e = 1, 2) = U[:d], P_se, U[d:], X_b, U[d:]^dag, P_se, U[:d]^dag;
C4 = echo 1, Z_m, echo 2, readout <Z_m>; off-diag = C4(no insertion) - mean over samples. Qubit index = position in the sorted list
of GridQubits; bit q of the dense index = qubit q."""
import json, zipfile, os, numpy as np
from rho_table import ap1, ap2
ZIP = os.environ.get("GZIP", "OTOC2_circuits.zip")
D4C = "OTOC2_circuits/fig4c_otoc2_18q_23q_27q_31q_36q"
DEPTH = {18: 14, 23: 16, 27: 17, 31: 18, 36: 20}; DSHIFT = {18: 2, 23: 0, 27: 1, 31: 2, 36: 2}
PX = np.array([[0, 1], [1, 0]], complex); PY = np.array([[0, -1j], [1j, 0]], complex); PZ = np.diag([1.0, -1.0]).astype(complex)

def phx(p, t):
    c, s = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2); X = np.exp(1j * np.pi * t / 2) * np.array([[c, -1j * s], [-1j * s, c]])
    Z = np.diag([1, np.exp(1j * np.pi * p)]); Zi = np.diag([1, np.exp(-1j * np.pi * p)]); return Z @ X @ Zi
def pfsim(th, ze, ch, ga, ph):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (ga + ze)) * c, -1j * np.exp(-1j * (ga - ch)) * s, 0],
                     [0, -1j * np.exp(-1j * (ga + ch)) * s, np.exp(-1j * (ga - ze)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * ga + ph))]])

GCACHE = os.environ.get("GCACHE", "")
def cached_meta(nq):
    if not GCACHE: raise RuntimeError(f"{nq}q circuits: set GCACHE to the output directory of google_pickle.py")
    return json.load(open(os.path.join(GCACHE, str(nq), "meta.json")))
def published_offdiag(nq):                                            # Google's precomputed exact values (fig4c run.py; 40q: fig3e)
    if nq == 40: return np.array(cached_meta(40)["values"])
    if nq not in DEPTH: raise ValueError(f"no exact values for {nq} qubits (65q: device_offdiag)")
    z = zipfile.ZipFile(ZIP); r = z.read(D4C + "/run.py").decode()
    a = r.index("simulated_data = {"); b = r.index("}", a)
    import ast; data = ast.literal_eval(r[r.index("{", a):b + 1])     # literal dict of lists of floats; nothing is executed
    return np.array(data[nq])

def device_offdiag(nq):                                               # the experiment's values (65q, fig4a run.py); no exact values exist
    m = cached_meta(nq); assert m["values_are"] == "experiment"; return np.array(m["values"])

def load(nq, k):
    """circuit k of the nq-qubit set -> dict(n, moments of U as gate lists, butterfly qubits, measured qubit, depth, d)"""
    if nq in (40, 65):
        m = cached_meta(nq); depth, shift = m["depth"], m["shift"]; c = json.load(open(os.path.join(GCACHE, str(nq), f"circuit_{k}.json")))
    else:
        z = zipfile.ZipFile(ZIP); depth, shift = DEPTH[nq], DSHIFT[nq]; c = json.loads(z.read(f"{D4C}/circuits_{depth}/circuit_{k}.pkl"))
    M = c["moments"]
    qset = set()
    for m in M:
        for o in m["operations"]:
            for q in o.get("qubits", [o["qubit"]] if "qubit" in o else []): qset.add((q["row"], q["col"]))
    qs = sorted(qset); ix = {q: i for i, q in enumerate(qs)}; idx = lambda q: ix[(q["row"], q["col"])]
    mom = []
    for m in M[:2 * depth]:
        ops = []
        for o in m["operations"]:
            g = o["gate"]; t = g["cirq_type"]
            if t == "PhasedXPowGate": ops.append(("1q", phx(g["phase_exponent"], g["exponent"]), idx(o["qubits"][0])))
            elif t == "PhasedFSimGate": ops.append(("2q", pfsim(g["theta"], g["zeta"], g["chi"], g["gamma"], g["phi"]), idx(o["qubits"][0]), idx(o["qubits"][1])))
            else: raise ValueError(f"unexpected gate {t} in U")
        mom.append(ops)
    bf = [idx(o["qubit"]) for o in M[2 * depth]["operations"]]
    assert all(o["pauli"]["cirq_type"] == "_PauliX" for o in M[2 * depth]["operations"]), "butterfly moment is not X"
    qm = idx(M[-1]["operations"][0]["qubits"][0])
    # Insertion moment: the published values correspond to d = 2*(depth//2) + shift MOMENTS (two moments per cycle), not to
    # the archive's run.py, d = depth//2 + shift (which slices moments with a cycle count). At 18 qubits d = 16 correlates with
    # the published values at 0.996 and d = 9 only at 0.96 (gate G2 of rc/ref checks both).
    # 40q / 65q: the same rule with the offsets of run.py (2, 1); not checked by a scan of d (no dense simulation at that size)
    return dict(n=len(qs), qubits=qs, moments=mom, bf=bf, qm=qm, depth=depth, d=2 * (depth // 2) + shift)

def apply_moments(v, C, lo, hi, dag):
    n = C["n"]; rng = range(lo, hi)
    for mi in (reversed(rng) if dag else rng):
        ops = C["moments"][mi]
        for op in (reversed(ops) if dag else ops):
            if op[0] == "1q": ap1(v, op[1].conj().T if dag else op[1], op[2], n)
            else: ap2(v, op[1].conj().T if dag else op[1], op[2], op[3], n)
def pauli_string(v, P, n):
    for q, p in enumerate(P):
        if p: ap1(v, (PX, PY, PZ)[p - 1], q, n)
def echo(v, C, P):
    n, d, L = C["n"], C["d"], len(C["moments"])
    apply_moments(v, C, 0, d, False)
    if P is not None: pauli_string(v, P, n)
    apply_moments(v, C, d, L, False)
    for q in C["bf"]: ap1(v, PX, q, n)
    apply_moments(v, C, d, L, True)
    if P is not None: pauli_string(v, P, n)
    apply_moments(v, C, 0, d, True)
def c4_exact(C, P1=None, P2=None):
    """<Z_m> after echo(P1), Z_m, echo(P2) on |0...0>, dense"""
    n, qm = C["n"], C["qm"]; v = np.zeros(1 << n, complex); v[0] = 1
    echo(v, C, P1); ap1(v, PZ, qm, n); echo(v, C, P2)
    zs = 1 - 2 * ((np.arange(1 << n) >> qm) & 1); return float(np.vdot(v, zs * v).real)
def offdiag_exact(C, nsamp, rng):
    base = c4_exact(C); smp = [c4_exact(C, rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(nsamp)]
    return base, base - float(np.mean(smp)), smp
