#!/usr/bin/env python3
"""Synthetic OTOC^(2) circuits on a small rectangular lattice, modelled on the paper of the quantum-echo experiment (arXiv 2506.10191), with exact and
truncated C4. No external data needed. Library for rho_table.py, and a tool to find an operating point.
Circuit: t cycles, each = one single-qubit layer + one two-qubit layer. Coupler sets A, B, C, D as on the diamond lattice of the
experiment (x bonds with x-y even / odd = A / C, y bonds with x-y even / odd = B / D); PATTERN=slow applies ABCD repeatedly, under which
an excitation carried by the iSWAPs circles a plaquette (slow scrambling, broadening wavefront); rapid = ACBDBDAC; old = the x/y
parity classes, under which it moves ballistically.
  single-qubit gate exp(-i theta/2 (cos phi X + sin phi Y)), theta/pi in {0.25, 0.5, 0.75}, phi/pi uniform in [-1, 1]
  two-qubit gate iSWAP followed by CPHASE(0.35 rad) = fSim(pi/2, 0.35)
Operators: M = Z on q_m (corner, qubit 0), B = X on q_b; |0> is the +1 eigenstate of M. B(t) = U^dag B U, C = B(t) M.
  C2 = <0|C^2|0> (OTOC), C4 = <0|C^4|0> (OTOC^(2)) = <psi|M|psi> with psi = C^2|0>
Operating point: q_b on the wavefront of q_m, circuit-averaged C2 about 0.5.
C4_off-diag = C4 - (C4 averaged over a random Pauli string P inserted at cycle k in every application of U and U^dag; the same
P in all four copies of B(t) keeps the diagonal terms and randomizes the signs of the off-diagonal ones).
Modes (argv[1]):
  scan  Lx Ly tlist K0          circuit-averaged exact C2 for every q_b and t -> choose the operating point (env NPROC, 8)
  diag  Lx Ly t qb m K          top-m weight at the four truncation points versus the Porter-Thomas value (C4 protocol)
  run   Lx Ly t qb K nproc      exact and truncated C4 and C4_off (amplitude and observable-aware rule); env R (16, Pauli strings),
                                MLIST (kept amplitudes, comma list), W (3, weight of the observable term), TSV (output table)
  cone  Lx Ly t qb              size of the support of B(t) = U^dag X_qb U (backward light cone of q_b through the couplers)
The truncation here keeps the m largest amplitudes after every application of U and U^dag.
CUTS (env): all (default) | refocus = truncate only after U^dag (where the echo refocuses; the state after U is kept dense) |
mid = truncate only after U. A diagnostic of where the information is lost, not a scalable method."""
import os, sys, numpy as np
from multiprocessing import Pool
PHI2 = 0.35; THS = np.array([0.25, 0.5, 0.75]) * np.pi
PATTERN = os.environ.get("PATTERN", "slow")                       # slow (loops around plaquettes) | rapid | old
PX = np.array([[0, 1], [1, 0]], complex); PY = np.array([[0, -1j], [1j, 0]], complex); PZ = np.diag([1.0, -1.0]).astype(complex)
FS = np.array([[1, 0, 0, 0], [0, 0, -1j, 0], [0, -1j, 0, 0], [0, 0, 0, np.exp(-1j * PHI2)]])

def circuit(Lx, Ly, t, seed):
    n = Lx * Ly; rng = np.random.default_rng(seed); qid = lambda x, y: y * Lx + x
    if PATTERN == "old":                                           # x/y parity classes (behaves as rapid)
        HE = [(qid(x, y), qid(x + 1, y)) for y in range(Ly) for x in range(0, Lx - 1, 2)]
        HO = [(qid(x, y), qid(x + 1, y)) for y in range(Ly) for x in range(1, Lx - 1, 2)]
        VE = [(qid(x, y), qid(x, y + 1)) for x in range(Lx) for y in range(0, Ly - 1, 2)]
        VO = [(qid(x, y), qid(x, y + 1)) for x in range(Lx) for y in range(1, Ly - 1, 2)]
        BS = [b for b in (HE, HO, VE, VO) if b]
    else:                                                          # Google couplers on the rotated (diamond) lattice
        A = [(qid(x, y), qid(x + 1, y)) for y in range(Ly) for x in range(Lx - 1) if (x - y) % 2 == 0]
        Cc = [(qid(x, y), qid(x + 1, y)) for y in range(Ly) for x in range(Lx - 1) if (x - y) % 2 == 1]
        B = [(qid(x, y), qid(x, y + 1)) for x in range(Lx) for y in range(Ly - 1) if (x - y) % 2 == 0]
        D = [(qid(x, y), qid(x, y + 1)) for x in range(Lx) for y in range(Ly - 1) if (x - y) % 2 == 1]
        BS = [A, B, Cc, D] if PATTERN == "slow" else [A, Cc, B, D, B, D, A, Cc]   # slow ABCD (loops), rapid ACBDBDAC
    cyc = []
    for c in range(t):
        sq = []
        for q in range(n):
            th = THS[rng.integers(3)]; ph = rng.uniform(-np.pi, np.pi)
            G = np.cos(th / 2) * np.eye(2) - 1j * np.sin(th / 2) * (np.cos(ph) * PX + np.sin(ph) * PY); sq.append((G, q))
        cyc.append((sq, BS[c % len(BS)]))
    return n, cyc

class Sim:
    def __init__(self, n, cyc, qb, m=None, P=None, k=None):
        self.n, self.cyc, self.qb, self.m, self.P, self.k = n, cyc, qb, m, P, k
        self.idx = np.arange(1 << n, dtype=np.int64); self.v = np.zeros(1 << n, complex); self.v[0] = 1; self.snap = []
    def ap1(self, G, q):
        idx = self.idx; b0 = idx[((idx >> q) & 1) == 0]; b1 = b0 | (1 << q); a0 = self.v[b0]; a1 = self.v[b1]
        self.v[b0] = G[0, 0] * a0 + G[0, 1] * a1; self.v[b1] = G[1, 0] * a0 + G[1, 1] * a1
    def ap2(self, G, a, b):
        idx = self.idx; base = idx[(((idx >> a) & 1) == 0) & (((idx >> b) & 1) == 0)]
        ii = [base, base | (1 << b), base | (1 << a), base | (1 << a) | (1 << b)]; nw = G @ np.stack([self.v[i] for i in ii])
        for kk in range(4): self.v[ii[kk]] = nw[kk]
    def pauli(self):
        for q, p in enumerate(self.P):
            if p: self.ap1((PX, PY, PZ)[p - 1], q)
    def U(self, dag):
        cs = list(range(len(self.cyc)))
        for c in (reversed(cs) if dag else cs):
            sq, bonds = self.cyc[c]
            if dag:
                if self.P is not None and c == self.k - 1: self.pauli()   # mirror of the insertion after cycle k
                for (a, b) in reversed(bonds): self.ap2(FS.conj().T, a, b)
                for (G, q) in reversed(sq): self.ap1(G.conj().T, q)
            else:
                for (G, q) in sq: self.ap1(G, q)
                for (a, b) in bonds: self.ap2(FS, a, b)
                if self.P is not None and c == self.k - 1: self.pauli()
    def trunc(self):
        self.snap.append(np.abs(self.v) ** 2)
        if self.m is None or np.count_nonzero(self.v) <= self.m: return
        thr = np.partition(np.abs(self.v), -self.m)[-self.m]; self.v = np.where(np.abs(self.v) >= thr, self.v, 0)
    def Bt(self):                                                  # psi <- U^dag X_qb U psi (truncating after U and U^dag)
        self.U(False); self.trunc(); self.ap1(PX, self.qb); self.U(True); self.trunc()
    def readZ0(self):
        s = 1 - 2 * (self.idx & 1); return float(np.vdot(self.v, s * self.v).real)
    def C2(self): self.Bt(); return self.readZ0()                  # <0|B(t) M B(t)|0>, M|0> = |0>
    def C4(self):
        self.Bt(); self.v = (1 - 2 * (self.idx & 1)) * self.v; self.Bt(); return self.readZ0()

def scan_task(a):
    Lx, Ly, t, s = a; n, cyc = circuit(Lx, Ly, t, 5000 + s)
    return t, s, [Sim(n, cyc, qb).C2() for qb in range(n)]

# ---- observable-aware rule: two passes, chi truncated to m on the way back, as in the orbital engine ----
W_SEL = os.environ.get("W", "3")
CUTS = os.environ.get("CUTS", "all")
CUT_MID, CUT_REF = CUTS in ("all", "mid"), CUTS in ("all", "refocus")
def ops_C4(n, cyc, qb, P=None, k=None):
    """time-ordered (apply, adjoint, truncate_after) for psi = B(t) M B(t)|0>, readout <psi|M|psi>"""
    S = Sim(n, cyc, qb, None, P, k); zs = (1 - 2 * (S.idx & 1)).astype(float)
    def U(dag):
        def f(v): S.v = v.copy(); S.U(dag); return S.v
        return f
    def X(v): S.v = v.copy(); S.ap1(PX, qb); return S.v
    Mz = lambda v: zs * v
    return [(U(False), U(True), CUT_MID), (X, X, False), (U(True), U(False), CUT_REF), (Mz, Mz, False),
            (U(False), U(True), CUT_MID), (X, X, False), (U(True), U(False), CUT_REF)], zs
def topm(v, m):
    if m is None or m >= v.size or np.count_nonzero(v) <= m: return v
    thr = np.partition(np.abs(v), -m)[-m]; return np.where(np.abs(v) >= thr, v, 0)
def sel(v, chi, m, w):
    if m is None or m >= v.size or np.count_nonzero(v) <= m: return v
    a = np.abs(v); c = np.abs(chi); f = a * a / max((a * a).sum(), 1e-300); g = a * c / max((a * c).sum(), 1e-300)
    sc = f + float(w) * g; thr = np.partition(sc, -m)[-m]; return np.where(sc >= thr, v, 0)
def fwd(ops, n, m, chis=None):
    v = np.zeros(1 << n, complex); v[0] = 1
    for i, (ap, _, tr) in enumerate(ops):
        v = ap(v)
        if tr: v = topm(v, m) if chis is None else sel(v, chis[i], m, W_SEL)
    return v
def bwd(ops, chi_end, m):
    chi = chi_end.copy(); chis = [None] * len(ops)
    for i in range(len(ops) - 1, -1, -1):
        chis[i] = chi.copy(); chi = ops[i][1](chi)
        if i > 0 and ops[i - 1][2]: chi = topm(chi, m)
    return chis
def c4_methods(n, cyc, qb, m, P=None, k=None):
    """amplitude and unified-rule C4 at budget m (exact when m is None)"""
    ops, zs = ops_C4(n, cyc, qb, P, k); rd = lambda v: float(np.vdot(v, zs * v).real)
    va = fwd(ops, n, m)
    if m is None: return rd(va), rd(va)
    vb = fwd(ops, n, m, bwd(ops, zs * va, m)); return rd(va), rd(vb)

def run_task(a):
    Lx, Ly, t, qb, s, R, MLIST = a; n, cyc = circuit(Lx, Ly, t, 5000 + s); rng = np.random.default_rng(9000 + s); k = t // 2
    Ps = [rng.integers(0, 4, n) for _ in range(R)]; out = {}
    for m in [None] + MLIST:
        tag = "exact" if m is None else f"m{m}"
        c4a, c4b = c4_methods(n, cyc, qb, m); pa = [c4_methods(n, cyc, qb, m, P, k) for P in Ps]
        out[f"C4_amp_{tag}"] = c4a; out[f"off_amp_{tag}"] = c4a - np.mean([x[0] for x in pa])
        if m is not None: out[f"C4_B{W_SEL}_{tag}"] = c4b; out[f"off_B{W_SEL}_{tag}"] = c4b - np.mean([x[1] for x in pa])
    return s, out

def pear(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float("nan") if a.std() < 1e-14 or b.std() < 1e-14 else float(np.corrcoef(a, b)[0, 1])
def snr(r): return float("nan") if not np.isfinite(r) else (float("inf") if r >= 1 else 1 / np.sqrt(2 * (1 - r)))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "scan":
        Lx, Ly = int(sys.argv[2]), int(sys.argv[3]); tl = [int(x) for x in sys.argv[4].split(",")]; K0 = int(sys.argv[5])
        n = Lx * Ly; nproc = int(os.environ.get("NPROC", "8"))
        with Pool(nproc) as pool: res = pool.map(scan_task, [(Lx, Ly, t, s) for t in tl for s in range(K0)])
        dist = lambda q: (q % Lx) + (q // Lx)
        for t in tl:
            M = np.array([r[2] for r in res if r[0] == t]); mean = M.mean(0); sd = M.std(0)
            best = min(range(1, n), key=lambda q: (abs(mean[q] - 0.5), -dist(q)))
            print(f"t={t:2d}  mean C2 by q_b (distance from q_m): " + " ".join(f"{q}(d{dist(q)}):{mean[q]:.2f}" for q in range(1, n)))
            print(f"      chosen q_b={best} d={dist(best)} mean C2={mean[best]:.3f} sd={sd[best]:.3f}", flush=True)
    elif mode == "diag":
        Lx, Ly, t, qb, m, K = (int(x) for x in sys.argv[2:8]); n = Lx * Ly; dim = 1 << n
        pt = m / dim * (1 + np.log(dim / m))
        for s in range(K):
            nn, cyc = circuit(Lx, Ly, t, 5000 + s); S = Sim(nn, cyc, qb); c4 = S.C4()
            w = [np.sort(p)[::-1][:m].sum() / p.sum() for p in S.snap]
            print(f"seed {s}: C4={c4:+.4f}  top-{m} weight at the four cuts " + " ".join(f"{x:.3f}" for x in w) + f"   (Porter-Thomas {pt:.3f})", flush=True)
    elif mode == "cone":
        Lx, Ly, t, qb = (int(x) for x in sys.argv[2:6]); n, cyc = circuit(Lx, Ly, t, 5000)
        S = {qb}
        for c in reversed(range(t)):                               # Heisenberg: X_qb spreads backwards through U's couplers
            for (a, b) in cyc[c][1]:
                if a in S or b in S: S |= {a, b}
        print(f"{Lx}x{Ly} t={t} q_b={qb}: support of B(t) = {len(S)} of {n} qubits; q_m=0 inside: {0 in S}", flush=True)
    elif mode == "run":
        Lx, Ly, t, qb, K, nproc = (int(x) for x in sys.argv[2:8]); R = int(os.environ.get("R", "16"))
        MLIST = [int(float(x)) for x in os.environ.get("MLIST", "500,2000,8000").split(",")]
        print(f"# rho_faithful run {Lx}x{Ly} t={t} q_b={qb} K={K} R={R} MLIST={MLIST} CUTS={CUTS} (insertion cycle {t // 2})", flush=True)
        with Pool(nproc) as pool: res = pool.map(run_task, [(Lx, Ly, t, qb, s, R, MLIST) for s in range(K)])
        keys = list(res[0][1].keys())
        if os.environ.get("TSV"):
            with open(os.environ["TSV"], "w") as f:
                f.write("seed\t" + "\t".join(keys) + "\n")
                for s, o in res: f.write(f"{s}\t" + "\t".join(f"{o[k]:.10e}" for k in keys) + "\n")
        for q in ("C4", "off"):
            ex = [o[f"{q}_amp_exact"] for _, o in res]
            print(f"  {q}: exact mean {np.mean(ex):+.4f} sd {np.std(ex):.4f}", flush=True)
            for meth in ("amp", f"B{W_SEL}"):
                print(f"    {meth:4s} " + "  ".join(f"m={m}: rho {pear(ex, [o[f'{q}_{meth}_m{m}'] for _, o in res]):+.3f} SNR {snr(pear(ex, [o[f'{q}_{meth}_m{m}'] for _, o in res])):.2f}" for m in MLIST), flush=True)
        print("# done", flush=True)
