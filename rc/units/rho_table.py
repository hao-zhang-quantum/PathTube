#!/usr/bin/env python3
"""PathTube truncation rules and MPS at equal parameter count on the synthetic lattice circuits of rho_faithful.py, plus the dense gate kernels
(ap1, ap2), topm_set, pear, snr and mps_params that the other files of rc/units import.
Target quantity: C4_off = C4 - mean over R random Pauli strings inserted at cycle t/2 in every U and U^dag (same string in all
copies). Metric: SNR = 1/sqrt(2(1-rho)), rho = Pearson over K circuits against the exact value.
Methods (each returns C4 and the R inserted C4's; parameters = numbers stored per run):
  exact          dense state vector
  pt_block m     amplitude truncation to m after every U and U^dag (U itself dense: not feasible at 40 qubits)
  pt_layer m     truncation to m after every cycle
  pt_lock m      as pt_layer, but the original and the R inserted branches run in lockstep and keep one common support
                 (the m largest sum_b |v_b|^2): truncation errors are shared, so they cancel in C4 - mean_b C4_b
  pt_rmid_ref m  at the end of every U (the echo midpoint, a Porter-Thomas state) keep a state-independent random subset S of
                 m basis states, the same S for all 1+R branches (S drawn per circuit and per cut from a fixed seed); at the end
                 of every U^dag (refocus, concentrated) keep the m largest per branch. E[P_S] = (m/2^n) * 1, so the midpoint cut
                 is a uniform rescaling plus zero-mean noise shared by the branches; rho is scale-invariant. RS independent
                 subsets are averaged.
  pt_rmid_full m only the random midpoint cut (refocus untouched): diagnostic
  pt_rcross m    the bra and the ket get independent random midpoint subsets: C4 = Re <psi_a| Z |psi_b> with psi_a, psi_b
                 from independent subsets (refocus untouched). The same subset on both sides averages P_S rho P_S, which mixes in
                 the dephased rho, a bias that averaging does not remove; independent sides give E = (m/2^n)^4 * C4 exactly, so
                 the noise falls as 1/sqrt(RS) without a floor. RS pairs are averaged.
  mps chi        quimb CircuitMPS, gate by gate, max_bond chi (cutoff 1e-12); parameters sum_l chi_{l-1} 2 chi_l
State convention as rho_faithful.Sim: bit q of the basis index = qubit q; a two-qubit gate on (a, b) acts in the basis
|bit_a bit_b> with a the higher bit. GATE=1 prints the untruncated limits (pt_* with m = 2^n, mps with chi = 2^(n/2)) against exact and exits.
usage: python rho_table.py Lx Ly t qb K nproc     env: R (16), RS (1), METHODS, PT_M (list), MPS_CHI (list), PATTERN, QUIMB_PATH, TSV, GATE"""
import os, sys, numpy as np
from multiprocessing import Pool
from rho_faithful import circuit, FS, PX, PY, PZ, pear, snr

def ap1(v, G, q, n):                                             # in place on a dense vector (C order: qubit q = axis n-1-q)
    w = v.reshape(1 << (n - 1 - q), 2, 1 << q); a0 = w[:, 0, :].copy(); a1 = w[:, 1, :]
    w[:, 0, :] = G[0, 0] * a0 + G[0, 1] * a1; w[:, 1, :] = G[1, 0] * a0 + G[1, 1] * a1
def ap2(v, G, a, b, n):
    hi, lo = max(a, b), min(a, b)
    w = v.reshape(1 << (n - 1 - hi), 2, 1 << (hi - lo - 1), 2, 1 << lo)
    sa = (slice(None), None, slice(None), None, slice(None))
    blocks = {}
    for ba in (0, 1):
        for bb in (0, 1):
            ih, il = (ba, bb) if a == hi else (bb, ba); blocks[(ba, bb)] = w[:, ih, :, il, :].copy()
    for ba in (0, 1):
        for bb in (0, 1):
            ih, il = (ba, bb) if a == hi else (bb, ba); r = 2 * ba + bb
            w[:, ih, :, il, :] = G[r, 0] * blocks[(0, 0)] + G[r, 1] * blocks[(0, 1)] + G[r, 2] * blocks[(1, 0)] + G[r, 3] * blocks[(1, 1)]
def pauli(v, P, n):
    for q, p in enumerate(P):
        if p: ap1(v, (PX, PY, PZ)[p - 1], q, n)
def cycle(v, cyc, c, n, dag, P, k):                               # one cycle (and its Pauli insertion) of U or U^dag
    sq, bonds = cyc[c]
    if dag:
        if P is not None and c == k - 1: pauli(v, P, n)
        for (a, b) in reversed(bonds): ap2(v, FS.conj().T, a, b, n)
        for (G, q) in reversed(sq): ap1(v, G.conj().T, q, n)
    else:
        for (G, q) in sq: ap1(v, G, q, n)
        for (a, b) in bonds: ap2(v, FS, a, b, n)
        if P is not None and c == k - 1: pauli(v, P, n)
def program(t):                                                   # C4 protocol: M, [U, X, U^dag, M] x 2 ... as rho_faithful.C4
    ops = []
    for rep in range(2):
        ops += [("U", c) for c in range(t)] + [("X",)] + [("Ud", c) for c in reversed(range(t))]
        if rep == 0: ops.append(("M",))
    return ops                                                     # M|0> = |0> at the start; readout <psi|M|psi> at the end
def topm_set(score, m):
    if m >= score.size: return None
    thr = np.partition(score, -m)[-m]; return score >= thr
def run_pt(n, cyc, qb, Ps, k, m, mode, seed=0):
    """mode: block | layer | lock. Returns C4 for the original (P=None) and each inserted string."""
    t = len(cyc); ops = program(t); zs = (1 - 2 * (np.arange(1 << n) & 1)).astype(float)
    branches = [None] + list(Ps); V = [np.zeros(1 << n, complex) for _ in branches]
    for v in V: v[0] = 1
    for i, op in enumerate(ops):
        for v, P in zip(V, branches):
            if op[0] == "U": cycle(v, cyc, op[1], n, False, P, k)
            elif op[0] == "Ud": cycle(v, cyc, op[1], n, True, P, k)
            elif op[0] == "X": ap1(v, PX, qb, n)
            else: v *= zs
        end_U = op[0] in ("U", "Ud") and (i + 1 == len(ops) or ops[i + 1][0] != op[0])
        if mode.startswith("rmid") and end_U and m < (1 << n):
            if op[0] == "U":                                       # midpoint: common state-independent random subset
                keep = np.zeros(1 << n, bool); keep[np.random.default_rng(seed * 1000 + i).choice(1 << n, m, replace=False)] = True
                for v in V: v[~keep] = 0
            elif mode == "rmid_ref":                               # refocus: m largest per branch
                for v in V:
                    kk = topm_set(np.abs(v) ** 2, m)
                    if kk is not None: v[~kk] = 0
            continue
        cut = (mode == "block" and end_U) or (mode in ("layer", "lock") and op[0] in ("U", "Ud"))
        if not cut or m >= (1 << n): continue
        if mode == "lock":
            keep = topm_set(sum(np.abs(v) ** 2 for v in V), m)
            if keep is not None:
                for v in V: v[~keep] = 0
        else:
            for v in V:
                keep = topm_set(np.abs(v) ** 2, m)
                if keep is not None: v[~keep] = 0
    if os.environ.get("_RETURN_STATES"): return V
    return [float(np.vdot(v, zs * v).real) for v in V]
def run_mps(n, cyc, qb, Ps, k, chi):
    if os.environ.get("QUIMB_PATH"): sys.path.insert(0, os.environ["QUIMB_PATH"])
    import quimb.tensor as qtn
    t = len(cyc); out = []
    for P in [None] + list(Ps):
        circ = qtn.CircuitMPS(n, gate_opts=dict(max_bond=chi, cutoff=1e-12))
        def g1(G, q): circ.apply_gate_raw(G, (n - 1 - q,))        # quimb site 0 = most significant = our qubit n-1
        def g2(G, a, b): circ.apply_gate_raw(G, (n - 1 - a, n - 1 - b))
        def cyc_apply(c, dag):
            sq, bonds = cyc[c]
            if dag:
                if P is not None and c == k - 1:
                    for q, p in enumerate(P):
                        if p: g1((PX, PY, PZ)[p - 1], q)
                for (a, b) in reversed(bonds): g2(FS.conj().T, a, b)
                for (G, q) in reversed(sq): g1(G.conj().T, q)
            else:
                for (G, q) in sq: g1(G, q)
                for (a, b) in bonds: g2(FS, a, b)
                if P is not None and c == k - 1:
                    for q, p in enumerate(P):
                        if p: g1((PX, PY, PZ)[p - 1], q)
        for op in program(t):
            if op[0] == "U": cyc_apply(op[1], False)
            elif op[0] == "Ud": cyc_apply(op[1], True)
            elif op[0] == "X": g1(PX, qb)
            else: g1(PZ, 0)
        out.append(float(np.real(circ.local_expectation(PZ, n - 1))))
    return out
def mps_params(n, chi): D = [min(chi, 2 ** min(l, n - l)) for l in range(n + 1)]; return sum(D[l - 1] * 2 * D[l] for l in range(1, n + 1))

R = int(os.environ.get("R", "16")); RS = int(os.environ.get("RS", "1"))
METHODS = os.environ.get("METHODS", "pt_block,pt_layer,pt_lock,mps").split(",")
def task(a):
    Lx, Ly, t, qb, s, PT_M, MPS_CHI = a; n, cyc = circuit(Lx, Ly, t, 5000 + s); rng = np.random.default_rng(9000 + s); k = t // 2
    Ps = [rng.integers(0, 4, n) for _ in range(R)]; out = {}
    def put(tag, vals): out[f"C4_{tag}"] = vals[0]; out[f"off_{tag}"] = vals[0] - float(np.mean(vals[1:]))
    put("exact", run_pt(n, cyc, qb, Ps, k, 1 << n, "layer"))
    for meth in METHODS:
        if meth == "pt_rcross":                                  # independent bra / ket subsets
            zs = (1 - 2 * (np.arange(1 << n) & 1)).astype(float)
            for m in PT_M:
                acc = np.zeros(1 + R); os.environ["_RETURN_STATES"] = "1"
                for r in range(RS):
                    Va = run_pt(n, cyc, qb, Ps, k, m, "rmid_full", seed=7919 * s + 2 * r)
                    Vb = run_pt(n, cyc, qb, Ps, k, m, "rmid_full", seed=7919 * s + 2 * r + 1)
                    acc += np.array([float(np.vdot(a, zs * b).real) for a, b in zip(Va, Vb)])
                os.environ.pop("_RETURN_STATES"); put(f"{meth}_{m}", list(acc / RS))
        elif meth.startswith("pt_rmid"):                           # average RS independent subsets
            for m in PT_M:
                runs = [run_pt(n, cyc, qb, Ps, k, m, meth[3:], seed=7919 * s + r) for r in range(RS)]
                put(f"{meth}_{m}", list(np.mean(runs, axis=0)))
        elif meth.startswith("pt_"):
            for m in PT_M: put(f"{meth}_{m}", run_pt(n, cyc, qb, Ps, k, m, meth[3:]))
        elif meth == "mps":
            for chi in MPS_CHI: put(f"mps_{chi}", run_mps(n, cyc, qb, Ps, k, chi))
    return s, out

if __name__ == "__main__":
    Lx, Ly, t, qb, K, nproc = (int(x) for x in sys.argv[1:7]); n = Lx * Ly
    PT_M = [int(float(x)) for x in os.environ.get("PT_M", "500,2000,8000").split(",")]
    MPS_CHI = [int(x) for x in os.environ.get("MPS_CHI", "8,16,32,64").split(",")]
    if os.environ.get("GATE"):                                    # untruncated limits must equal exact
        nn, cyc = circuit(Lx, Ly, t, 5000); rng = np.random.default_rng(9000); Ps = [rng.integers(0, 4, nn) for _ in range(2)]
        ex = run_pt(nn, cyc, qb, Ps, t // 2, 1 << nn, "layer")
        from rho_faithful import Sim
        ref = Sim(nn, cyc, qb).C4()
        print(f"# gate: exact(rho_table) {ex[0]:.12f} vs rho_faithful.Sim {ref:.12f} diff {abs(ex[0]-ref):.1e}")
        for mode in ("block", "lock"):
            v = run_pt(nn, cyc, qb, Ps, t // 2, 1 << nn, mode); print(f"# gate: pt_{mode} full {max(abs(a-b) for a, b in zip(v, ex)):.1e}")
        v = run_mps(nn, cyc, qb, Ps, t // 2, 2 ** (nn // 2)); print(f"# gate: mps chi=2^(n/2) {max(abs(a-b) for a, b in zip(v, ex)):.1e}", flush=True)
        sys.exit(0)
    print(f"# rho_table {Lx}x{Ly} t={t} q_b={qb} K={K} R={R} METHODS={METHODS} PT_M={PT_M} MPS_CHI={MPS_CHI} (dim {1 << n})", flush=True)
    with Pool(nproc) as pool: res = pool.map(task, [(Lx, Ly, t, qb, s, PT_M, MPS_CHI) for s in range(K)])
    keys = list(res[0][1].keys())
    if os.environ.get("TSV"):
        with open(os.environ["TSV"], "w") as f:
            f.write("seed\t" + "\t".join(keys) + "\n")
            for s, o in res: f.write(f"{s}\t" + "\t".join(f"{o[k]:.12e}" for k in keys) + "\n")
    for q in ("C4", "off"):
        ex = [o[f"{q}_exact"] for _, o in res]; print(f"  {q}: exact mean {np.mean(ex):+.4f} sd {np.std(ex):.4f}")
        for key in keys:
            if not key.startswith(q + "_") or key.endswith("exact"): continue
            tag = key[len(q) + 1:]; r = pear(ex, [o[key] for _, o in res])
            par = mps_params(n, int(tag.split("_")[1])) if tag.startswith("mps") else int(tag.split("_")[-1])
            print(f"    {tag:16s} params {par:>9d} ({par / (1 << n):7.2%} of 2^n)  rho {r:+.3f}  SNR {snr(r):.2f}", flush=True)
    print("# done", flush=True)
