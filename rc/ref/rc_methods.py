"""The methods compared on the OTOC^(2) protocol: the reference implementation of PathTube on qubits. Vectors are dense, of length 2^n; a truncated
run keeps m nonzero amplitudes, so the parameter count is m while the memory stays 2^n.
  pt_block / pt_layer / pt_rmid   truncation in the computational basis (run_pt): at the end of every U and U^dag / after every moment /
                                  the m largest at the end of U^dag and a state-independent random subset at the end of U
  pt_layer_pf / pt_layer_pfno     co-moving product frame, without / with rotation to the natural orbitals before the cut (run_pf)
  pt_pfno_B                       observable-aware selection in two passes, in the realigned co-moving frame (run_pf_b)
  mps                             quimb CircuitMPS, max_bond chi (run_mps)
Every function returns C4 per branch; strings[0] = None is the branch without insertion, the others are pairs (s1, s2) of Pauli strings.
Every truncation reports kept/m into rc_linalg.KEPT (all entries tied with the threshold are kept, so the ratio can exceed 1).
Test hooks: run_pf(realign_always=True) and run_pf_b(adjcheck=True) run the frame and two-pass code paths without truncation, and
run_pt(trace=list) records where truncation acts (gate G3)."""
import os, sys, numpy as np
from rc_linalg import ap1, ap2, topm_set, pauli_string, PX, PY, PZ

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

def run_pt(C, strings, m, mode, seed=0, trace=None):
    """C4 per branch (strings[0] = None: no insertion; others (s1, s2)); computational basis, truncation by |amplitude|"""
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
        end_fwd = not op[2] and (nxt is None or nxt[0] == "X"); end_bwd = op[2] and (nxt is None or nxt[0] == "Z")   # end of U / of U^dag
        if mode == "layer" or (mode == "block" and (end_fwd or end_bwd)) or (mode == "rmid" and end_bwd):
            if trace is not None: trace.append(("amp", i))
            for v in V:
                kk = topm_set(np.abs(v) ** 2, m)
                if kk is not None: v[~kk] = 0
        elif mode == "rmid" and end_fwd:
            if trace is not None: trace.append(("rand", i))
            keep = np.zeros(N, bool); keep[np.random.default_rng(seed * 1000 + i).choice(N, m, replace=False)] = True
            for v in V: v[~keep] = 0
    return [float(np.vdot(v, zs * v).real) for v in V]

def realign_q(v, Fl, q, n):
    """rotate qubit q to its reduced-density eigenbasis (largest weight -> |0>, closest to identity); Fl[0] = its frame, updated"""
    w = v.reshape(1 << (n - 1 - q), 2, 1 << q); a0, a1 = w[:, 0, :], w[:, 1, :]
    rho = np.array([[np.vdot(a0, a0), np.vdot(a1, a0)], [np.vdot(a0, a1), np.vdot(a1, a1)]])
    if rho.trace().real <= 0: return np.eye(2, dtype=complex)
    _, W = np.linalg.eigh(rho); W = W[:, ::-1]
    if abs(W[0, 1]) > abs(W[0, 0]): W = W[:, ::-1]
    W = W * np.exp(-1j * np.angle(np.diag(W)))[None, :]
    ap1(v, W.conj().T, q, n); Fl[0] = Fl[0] @ W; return W
def _frame_op(op, st, F, C):                                         # non-moment ops only update frames (free)
    if op[0] == "P":
        if st is not None:
            for q, p in enumerate(st[op[1]]):
                if p: F[q] = (PX, PY, PZ)[p - 1] @ F[q]
    elif op[0] == "X":
        for q in C["bf"]: F[q] = PX @ F[q]
    else: F[C["qm"]] = PZ @ F[C["qm"]]

def run_pf(C, strings, m, realign_on, realign_always=False):
    """co-moving product frame: 1q gates, Paulis, X, Z update 2x2 frames; 2q gates act as (F_a x F_b)^dag G (F_a x F_b);
    truncation to m after every moment with a 2q gate (pfno: realignment first)"""
    n, qm = C["n"], C["qm"]; ops = program(C); N = 1 << n; out = []
    for st in strings:                                               # branches one at a time (each has its own frames)
        v = np.zeros(N, complex); v[0] = 1; F = [np.eye(2, dtype=complex) for _ in range(n)]
        for op in ops:
            if op[0] != "m": _frame_op(op, st, F, C); continue
            gates = C["moments"][op[1]]; two = False
            for g in (reversed(gates) if op[2] else gates):
                G = g[1].conj().T if op[2] else g[1]
                if g[0] == "1q": F[g[2]] = G @ F[g[2]]
                else:
                    a, b = g[2], g[3]; W = np.kron(F[a], F[b]); ap2(v, W.conj().T @ G @ W, a, b, n); two = True
            if two and (m < N or realign_always):
                if realign_on:
                    for q in range(n): Fl = [F[q]]; realign_q(v, Fl, q, n); F[q] = Fl[0]
                kk = topm_set(np.abs(v) ** 2, m)
                if kk is not None: v[~kk] = 0
        Mf = F[qm].conj().T @ PZ @ F[qm]; w = v.copy(); ap1(w, Mf, qm, n); out.append(float(np.vdot(v, w).real))
    return out

W_SEL = float(os.environ.get("W", "3"))
def run_pf_b(C, strings, m, w=W_SEL, adjcheck=False):
    """observable-aware rule, two passes: pass 0 = run_pf(pfno) recording every matrix applied to the vector; the backward sweep
    carries chi_end = Mf v_end back through the record (truncated to m at the same points); pass 1 replays the record and keeps
    the m largest |v|^2/sum + w |v chi|/sum. chi is truncated to its own m largest |chi|^2 (an approximate adjoint, as in the
    two-pass rule of the orbital engine), not with the masks of pass 0; the adjoint identity <v_t|chi_t> = C is exact only without
    truncation. The record stores the realignment W itself, so pass 1 replays pass 0 exactly. adjcheck (m >= N): run the record path
    untruncated and also return the largest deviation of <v_t|chi_t> from C over the truncation points and of the replayed C from
    pass 0 (both 0 up to rounding)"""
    n, qm = C["n"], C["qm"]; ops = program(C); N = 1 << n; out = []; dev_adj = dev_rep = 0.0
    for st in strings:
        v = np.zeros(N, complex); v[0] = 1; F = [np.eye(2, dtype=complex) for _ in range(n)]; rec = []   # pass 0 (records)
        for op in ops:
            if op[0] != "m": _frame_op(op, st, F, C); continue
            gates = C["moments"][op[1]]; two = False
            for g in (reversed(gates) if op[2] else gates):
                G = g[1].conj().T if op[2] else g[1]
                if g[0] == "1q": F[g[2]] = G @ F[g[2]]
                else:
                    a, b = g[2], g[3]; W = np.kron(F[a], F[b]); Ge = W.conj().T @ G @ W; ap2(v, Ge, a, b, n); rec.append(("g", Ge, a, b)); two = True
            if two and (m < N or adjcheck):
                for q in range(n):                                    # realignment, recorded per qubit
                    Fl = [F[q]]; W = realign_q(v, Fl, q, n); F[q] = Fl[0]; rec.append(("r", W, q))
                rec.append(("t",)); kk = topm_set(np.abs(v) ** 2, m)
                if kk is not None: v[~kk] = 0
        Mf = F[qm].conj().T @ PZ @ F[qm]; w2 = v.copy(); ap1(w2, Mf, qm, n); c0 = float(np.vdot(v, w2).real)
        if m >= N and not adjcheck: out.append(c0); continue
        chi = v.copy(); ap1(chi, Mf, qm, n); chis = []                # backward sweep
        for r in reversed(rec):
            if r[0] == "t": chis.append(chi.copy()); kk = topm_set(np.abs(chi) ** 2, m); chi = chi if kk is None else np.where(kk, chi, 0)
            elif r[0] == "g": ap2(chi, r[1].conj().T, r[2], r[3], n)
            else: ap1(chi, r[1], r[2], n)                             # forward applied W^dag on q (realign_q); adjoint applies W
        chis = chis[::-1]; v = np.zeros(N, complex); v[0] = 1; it = 0   # pass 1 (replay)
        for r in rec:
            if r[0] == "g": ap2(v, r[1], r[2], r[3], n)
            elif r[0] == "r": ap1(v, r[1].conj().T, r[2], n)
            else:
                if adjcheck: dev_adj = max(dev_adj, abs(float(np.vdot(v, chis[it]).real) - c0))
                a2 = np.abs(v) ** 2; ac = np.abs(v) * np.abs(chis[it]); it += 1
                sc = a2 / max(a2.sum(), 1e-300) + w * ac / max(ac.sum(), 1e-300); kk = topm_set(sc, m)
                if kk is not None: v[~kk] = 0
        w2 = v.copy(); ap1(w2, Mf, qm, n); c1 = float(np.vdot(v, w2).real); out.append(c1); dev_rep = max(dev_rep, abs(c1 - c0))
    return (out, dev_adj, dev_rep) if adjcheck else out

def run_mps(C, strings, chi):
    """quimb CircuitMPS gate by gate (max_bond chi, cutoff 1e-12); quimb importable, or from the directory QUIMB_PATH"""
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
                        if p: g1((PX, PY, PZ)[p - 1], q)
            elif op[0] == "X":
                for q in C["bf"]: g1(PX, q)
            else: g1(PZ, qm)
        out.append(float(np.real(circ.local_expectation(PZ, n - 1 - qm))))
    return out
