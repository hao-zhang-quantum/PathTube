#!/usr/bin/env python3
"""PathTube truncation rules and MPS on Google's OTOC^(2) circuits at equal parameter count (dense vectors, CPU). program(), run_pt, run_pf and
run_mps are used by the unit engines and their gates; rc/ref is the cleaned reference implementation of the same methods (its gate G5
reproduces this driver's numbers digit for digit).
Protocol: google_circ.py. One sample = two random Pauli strings (s1 in echo 1, s2 in echo 2); off-diag = C4(no insertion) - mean over
NSAMP samples. Every method uses the same strings as the exact reference, so rho measures the method error only (the published values
carry their own 20-sample noise; their correlation with our exact reference is printed as well).
Methods (parameters = numbers stored per run):
  pt_block m     truncation to the m largest |amplitudes| after every U and U^dag (U itself dense: reference, not scalable)
  pt_layer m     truncation after every moment of U and U^dag
  pt_rmid m      U^dag ends: m largest; U ends (echo midpoints, Porter-Thomas states): a state-independent random subset of m,
                 shared by the 1+NSAMP branches, averaged over RS subsets (noise ~ 1/sqrt(RS) up to a floor)
  pt_layer_pf m  co-moving frame: every qubit carries a 2x2 frame F_q; single-qubit gates, Pauli
                 insertions, the butterfly X and the middle Z only update frames (free, no spreading); a two-qubit gate acts on
                 the state as (F_a x F_b)^dag G (F_a x F_b); truncation to m after every two-qubit moment; readout F_m^dag Z F_m
  pt_layer_pfno m as pt_layer_pf, and before every truncation each qubit is rotated to the eigenbasis of its one-body reduced
                 density matrix (closest to the current frame: continuity), the qubit analogue of natural orbitals
  pt_pfno_B m    observable-aware rule (two passes) in the co-moving frame with realignment: pass 0 = pt_layer_pfno, recording
                 every matrix that acts on the vector (frame-conjugated two-qubit gates, realignment rotations); backward sweep
                 chi_end = (F_m^dag Z F_m) v_end carried back with the recorded matrices, truncated to m at the same points;
                 pass 1 replays the recorded matrices and keeps the m largest s_a = |v_a|^2/sum + W |v_a chi_a|/sum (W = env, 3)
  mps chi        quimb CircuitMPS gate by gate, max_bond chi; parameters sum_l chi_{l-1} 2 chi_l (qubit order = sorted GridQubits)
usage: python rho_google.py nq nproc
env:   GZIP, NSAMP (20), NCIRC (50), METHODS (comma list), PT_M, MPS_CHI, RS (4), W (3), QUIMB_PATH, TSV"""
import os, sys, numpy as np
from multiprocessing import Pool
from google_circ import load, published_offdiag, PX, PZ, pauli_string
from rho_table import ap1, ap2, topm_set, pear, snr, mps_params

def program(C):                                                      # time-ordered ops of echo1, Z_m, echo2 (insertion slots)
    L = len(C["moments"]); d = C["d"]; ops = []
    for e in (0, 1):
        ops += [("m", i, False) for i in range(d)] + [("P", e)] + [("m", i, False) for i in range(d, L)] + [("X",)]
        ops += [("m", i, True) for i in reversed(range(d, L))] + [("P", e)] + [("m", i, True) for i in reversed(range(d))]
        if e == 0: ops.append(("Z",))
    return ops
def apply_moment(v, C, mi, dag):
    n = C["n"]; ops = C["moments"][mi]
    for op in (reversed(ops) if dag else ops):
        if op[0] == "1q": ap1(v, op[1].conj().T if dag else op[1], op[2], n)
        else: ap2(v, op[1].conj().T if dag else op[1], op[2], op[3], n)
def run_pt(C, strings, m, mode, seed=0):
    """C4 for each branch (strings[0] = None: no insertion; others = (s1, s2)); dense vectors with truncation"""
    n, qm = C["n"], C["qm"]; ops = program(C); N = 1 << n; zs = 1 - 2 * ((np.arange(N) >> qm) & 1)
    V = [np.zeros(N, complex) for _ in strings]
    for v in V: v[0] = 1
    for i, op in enumerate(ops):
        for v, st in zip(V, strings):
            if op[0] == "m": apply_moment(v, C, op[1], op[2])
            elif op[0] == "P":
                if st is not None: pauli_string(v, st[op[1]], n)
            elif op[0] == "X":
                for q in C["bf"]: ap1(v, PX, q, n)
            else: ap1(v, PZ, qm, n)
        if m >= N or op[0] != "m": continue
        nxt = ops[i + 1] if i + 1 < len(ops) else None
        end_fwd = not op[2] and (nxt is None or nxt[0] == "X"); end_bwd = op[2] and (nxt is None or nxt[0] == "Z" or nxt[0] == "m" and not nxt[2])
        if mode == "layer" or (mode == "block" and (end_fwd or end_bwd)) or (mode == "rmid" and end_bwd):
            for v in V:
                kk = topm_set(np.abs(v) ** 2, m)
                if kk is not None: v[~kk] = 0
        elif mode == "rmid" and end_fwd:
            keep = np.zeros(N, bool); keep[np.random.default_rng(seed * 1000 + i).choice(N, m, replace=False)] = True
            for v in V: v[~keep] = 0
    return [float(np.vdot(v, zs * v).real) for v in V]
PY = np.array([[0, -1j], [1j, 0]], complex)
def realign(v, F, n):
    """rotate each qubit to its reduced-density eigenbasis (largest weight -> |0>, closest to identity), update the frame"""
    for q in range(n):
        w = v.reshape(1 << (n - 1 - q), 2, 1 << q); a0, a1 = w[:, 0, :], w[:, 1, :]
        rho = np.array([[np.vdot(a0, a0), np.vdot(a1, a0)], [np.vdot(a0, a1), np.vdot(a1, a1)]])
        if rho.trace().real <= 0: continue
        _, W = np.linalg.eigh(rho); W = W[:, ::-1]
        if abs(W[0, 1]) > abs(W[0, 0]): W = W[:, ::-1]
        W = W * np.exp(-1j * np.angle(np.diag(W)))[None, :]
        ap1(v, W.conj().T, q, n); F[q] = F[q] @ W
def run_pf(C, strings, m, realign_on):
    n, qm = C["n"], C["qm"]; ops = program(C); N = 1 << n; zs = 1 - 2 * ((np.arange(N) >> qm) & 1); out = []
    for st in strings:                                               # branches one at a time (each has its own frames)
        v = np.zeros(N, complex); v[0] = 1; F = [np.eye(2, dtype=complex) for _ in range(n)]
        for op in ops:
            if op[0] == "m":
                gates = C["moments"][op[1]]; two = False
                for g in (reversed(gates) if op[2] else gates):
                    G = g[1].conj().T if op[2] else g[1]
                    if g[0] == "1q": F[g[2]] = G @ F[g[2]]
                    else:
                        a, b = g[2], g[3]; W = np.kron(F[a], F[b]); ap2(v, W.conj().T @ G @ W, a, b, n); two = True
                if two and m < N:
                    if realign_on: realign(v, F, n)
                    kk = topm_set(np.abs(v) ** 2, m)
                    if kk is not None: v[~kk] = 0
            elif op[0] == "P":
                if st is not None:
                    for q, p in enumerate(st[op[1]]):
                        if p: F[q] = (PX, PY, PZ)[p - 1] @ F[q]
            elif op[0] == "X":
                for q in C["bf"]: F[q] = PX @ F[q]
            else: F[qm] = PZ @ F[qm]
        Mf = F[qm].conj().T @ PZ @ F[qm]; w = v.copy(); ap1(w, Mf, qm, n); out.append(float(np.vdot(v, w).real))
    return out
W_SEL = float(os.environ.get("W", "3"))
def run_pf_b(C, strings, m, w=W_SEL):
    n, qm = C["n"], C["qm"]; ops = program(C); N = 1 << n; out = []
    for st in strings:
        v = np.zeros(N, complex); v[0] = 1; F = [np.eye(2, dtype=complex) for _ in range(n)]; rec = []   # pass 0 (records)
        for op in ops:
            if op[0] == "m":
                gates = C["moments"][op[1]]; two = False
                for g in (reversed(gates) if op[2] else gates):
                    G = g[1].conj().T if op[2] else g[1]
                    if g[0] == "1q": F[g[2]] = G @ F[g[2]]
                    else:
                        a, b = g[2], g[3]; W = np.kron(F[a], F[b]); Ge = W.conj().T @ G @ W; ap2(v, Ge, a, b, n); rec.append(("g", Ge, a, b)); two = True
                if two and m < N:
                    for q in range(n):                                # realignment, recorded per qubit
                        F0 = F[q].copy(); Fl = [F0]; realign_q(v, Fl, q, n); F[q] = Fl[0]; rec.append(("r", np.linalg.solve(F0, F[q]), q))
                    rec.append(("t",)); kk = topm_set(np.abs(v) ** 2, m)
                    if kk is not None: v[~kk] = 0
            elif op[0] == "P":
                if st is not None:
                    for q, p in enumerate(st[op[1]]):
                        if p: F[q] = (PX, PY, PZ)[p - 1] @ F[q]
            elif op[0] == "X":
                for q in C["bf"]: F[q] = PX @ F[q]
            else: F[qm] = PZ @ F[qm]
        Mf = F[qm].conj().T @ PZ @ F[qm]
        if m >= N: w2 = v.copy(); ap1(w2, Mf, qm, n); out.append(float(np.vdot(v, w2).real)); continue
        chi = v.copy(); ap1(chi, Mf, qm, n); chis = []                # backward sweep
        for r in reversed(rec):
            if r[0] == "t": chis.append(chi.copy()); kk = topm_set(np.abs(chi) ** 2, m); chi = chi if kk is None else np.where(kk, chi, 0)
            elif r[0] == "g": ap2(chi, r[1].conj().T, r[2], r[3], n)
            else: ap1(chi, r[1], r[2], n)                             # forward applied R^dag on q (realign_q); adjoint applies R
        chis = chis[::-1]; v = np.zeros(N, complex); v[0] = 1; it = 0   # pass 1 (replay)
        for r in rec:
            if r[0] == "g": ap2(v, r[1], r[2], r[3], n)
            elif r[0] == "r": ap1(v, r[1].conj().T, r[2], n)
            else:
                a2 = np.abs(v) ** 2; ac = np.abs(v) * np.abs(chis[it]); it += 1
                sc = a2 / max(a2.sum(), 1e-300) + w * ac / max(ac.sum(), 1e-300); kk = topm_set(sc, m)
                if kk is not None: v[~kk] = 0
        w2 = v.copy(); ap1(w2, Mf, qm, n); out.append(float(np.vdot(v, w2).real))
    return out
def realign_q(v, Fl, q, n):
    """one qubit of realign(): rotate qubit q to its reduced-density eigenbasis; Fl[0] is its frame (updated in place)"""
    w = v.reshape(1 << (n - 1 - q), 2, 1 << q); a0, a1 = w[:, 0, :], w[:, 1, :]
    rho = np.array([[np.vdot(a0, a0), np.vdot(a1, a0)], [np.vdot(a0, a1), np.vdot(a1, a1)]])
    if rho.trace().real <= 0: return
    _, W = np.linalg.eigh(rho); W = W[:, ::-1]
    if abs(W[0, 1]) > abs(W[0, 0]): W = W[:, ::-1]
    W = W * np.exp(-1j * np.angle(np.diag(W)))[None, :]
    ap1(v, W.conj().T, q, n); Fl[0] = Fl[0] @ W
def run_mps(C, strings, chi):
    if os.environ.get("QUIMB_PATH"): sys.path.insert(0, os.environ["QUIMB_PATH"])
    import quimb.tensor as qtn
    n, qm = C["n"], C["qm"]; out = []
    for st in strings:
        circ = qtn.CircuitMPS(n, gate_opts=dict(max_bond=chi, cutoff=1e-12))
        g1 = lambda G, q: circ.apply_gate_raw(G, (n - 1 - q,)); g2 = lambda G, a, b: circ.apply_gate_raw(G, (n - 1 - a, n - 1 - b))
        for op in program(C):
            if op[0] == "m":
                ops = C["moments"][op[1]]
                for o in (reversed(ops) if op[2] else ops):
                    if o[0] == "1q": g1(o[1].conj().T if op[2] else o[1], o[2])
                    else: g2(o[1].conj().T if op[2] else o[1], o[2], o[3])
            elif op[0] == "P":
                if st is not None:
                    for q, p in enumerate(st[op[1]]):
                        if p: g1((PX, np.array([[0, -1j], [1j, 0]]), PZ)[p - 1], q)
            elif op[0] == "X":
                for q in C["bf"]: g1(PX, q)
            else: g1(PZ, qm)
        out.append(float(np.real(circ.local_expectation(PZ, n - 1 - qm))))
    return out

NSAMP = int(os.environ.get("NSAMP", "20")); RS = int(os.environ.get("RS", "4"))
METHODS = os.environ.get("METHODS", "pt_block,pt_layer,pt_rmid,mps").split(",")
def task(a):
    nq, k, PT_M, MPS_CHI = a; C = load(nq, k); rng = np.random.default_rng(4242 + k)
    strings = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(NSAMP)]; out = {}
    def put(tag, vals): out[f"C4_{tag}"] = vals[0]; out[f"off_{tag}"] = vals[0] - float(np.mean(vals[1:]))
    put("exact", run_pt(C, strings, 1 << C["n"], "block"))
    for meth in METHODS:
        if meth == "pt_rmid":
            for m in PT_M: put(f"pt_rmid_{m}", list(np.mean([run_pt(C, strings, m, "rmid", seed=7919 * k + r) for r in range(RS)], axis=0)))
        elif meth == "pt_pfno_B":
            for m in PT_M: put(f"{meth}_{m}", run_pf_b(C, strings, m))
        elif meth in ("pt_layer_pf", "pt_layer_pfno"):
            for m in PT_M: put(f"{meth}_{m}", run_pf(C, strings, m, meth == "pt_layer_pfno"))
        elif meth.startswith("pt_"):
            for m in PT_M: put(f"{meth}_{m}", run_pt(C, strings, m, meth[3:]))
        elif meth == "mps":
            for chi in MPS_CHI: put(f"mps_{chi}", run_mps(C, strings, chi))
    return k, C["n"], out

if __name__ == "__main__":
    nq, nproc = int(sys.argv[1]), int(sys.argv[2]); NC = int(os.environ.get("NCIRC", "50"))
    PT_M = [int(float(x)) for x in os.environ.get("PT_M", "1000,4000,16000").split(",")]
    MPS_CHI = [int(x) for x in os.environ.get("MPS_CHI", "8,16,32,64").split(",")]
    print(f"# rho_google {nq}q circuits {NC} NSAMP {NSAMP} METHODS {METHODS} PT_M {PT_M} MPS_CHI {MPS_CHI} RS {RS}", flush=True)
    with Pool(nproc) as pool: res = pool.map(task, [(nq, k, PT_M, MPS_CHI) for k in range(NC)])
    n = res[0][1]; keys = list(res[0][2].keys()); pub = published_offdiag(nq)[:NC]
    if os.environ.get("TSV"):
        with open(os.environ["TSV"], "w") as f:
            f.write("circuit\tpublished\t" + "\t".join(keys) + "\n")
            for (k, _, o), p in zip(res, pub): f.write(f"{k}\t{p:.12e}\t" + "\t".join(f"{o[x]:.12e}" for x in keys) + "\n")
    ex = np.array([o["off_exact"] for _, _, o in res])
    print(f"  dim 2^{n}; off exact mean {ex.mean():+.4f} sd {ex.std():.4f}; corr(exact, published) {pear(ex, pub):.4f}")
    for q in ("C4", "off"):
        E = np.array([o[f"{q}_exact"] for _, _, o in res]); print(f"  {q}:")
        for key in keys:
            if not key.startswith(q + "_") or key.endswith("exact"): continue
            tag = key[len(q) + 1:]; Y = np.array([o[key] for _, _, o in res]); r = pear(E, Y)
            s = np.dot(Y, E) / np.dot(E, E) if np.dot(E, E) > 0 else 0; ns = np.std(Y - s * E) / abs(s * E.std()) if s != 0 else np.inf
            par = mps_params(n, int(tag.split("_")[1])) if tag.startswith("mps") else int(tag.split("_")[-1])
            print(f"    {tag:16s} params {par:>9d} ({par / (1 << n):7.2%})  rho {r:+.3f}  SNR {snr(r):.2f}  N/S {ns:8.2f}", flush=True)
    print("# done", flush=True)
