"""Exact 3x4 reference of the gates, independent of the mp_* modules: the Hubbard sector with 5 up and 5 down electrons in the site-ordered
bare basis (index = up string * nS + down string), sparse H, a singlet-covering state psi0 with two holes, Wilson f tables F[3], F[4],
doublon counts Dcnt, obs(), topk(). Imported by the gates; reads U from sys.argv[1]."""
import sys, itertools, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
U = float(sys.argv[1]); KS = [int(float(k)) for k in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1e3", "3e3", "1e4", "3e4", "1e5"])]
Lx, Ly = 4, 3; Ls = Lx * Ly; NU = ND = 5
HOLES = [(1, 0), (2, 2)]; DIM = [((0, 0), (0, 1)), ((2, 0), (3, 0)), ((1, 1), (2, 1)), ((3, 1), (3, 2)), ((0, 2), (1, 2))]
idx = lambda x, y: y * Lx + x
bonds = [(idx(x, y), idx(x + 1, y)) for y in range(Ly) for x in range(Lx - 1)] + [(idx(x, y), idx(x, y + 1)) for y in range(Ly - 1) for x in range(Lx)]
strs = [s for s in range(1 << Ls) if bin(s).count("1") == NU]; nS = len(strs); pos = {s: k for k, s in enumerate(strs)}
pc = lambda v: bin(v).count("1")
def hop_species():                                        # sum over bonds of -(c+_i c_j + c+_j c_i) on one species
    r, c, v = [], [], []
    for k, s in enumerate(strs):
        for i, j in bonds:
            for a, b in ((i, j), (j, i)):                 # c+_a c_b
                if (s >> b) & 1 and not (s >> a) & 1:
                    lo, hi = min(a, b), max(a, b); sign = (-1) ** pc(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)))
                    r.append(pos[s ^ (1 << b) ^ (1 << a)]); c.append(k); v.append(-1.0 * sign)
    return sp.csr_matrix((v, (r, c)), shape=(nS, nS))
Ts = hop_species(); I = sp.identity(nS, format="csr")
T = (sp.kron(Ts, I) + sp.kron(I, Ts)).tocsr()             # basis index = iu * nS + id; down operators commute with the up string
up = np.array(strs); occ = lambda s, i: (s >> i) & 1
Dcnt = np.array([[pc(su & sd) for sd in strs] for su in strs], dtype=float).ravel()
V = sp.diags(U * Dcnt); H = (T + V).tocsr()
Tc = T.tocoo(); dD = Dcnt[Tc.row] - Dcnt[Tc.col]
mk = lambda sel: sp.csr_matrix((Tc.data[sel], (Tc.row[sel], Tc.col[sel])), shape=T.shape)
Tp, Tm = mk(dD == 1), mk(dD == -1); S = ((Tp - Tm) / U).tocsr()
assert abs(sp.linalg.norm(Tm - Tp.T)) < 1e-12
# singlet covering state: prod_d (c+_{a up} c+_{b dn} - c+_{a dn} c+_{b up}) |0>, signs by reordering to (ups asc, dns asc)
psi0 = np.zeros(nS * nS)
for choice in itertools.product((0, 1), repeat=len(DIM)):
    ops, sg = [], 1.0
    for (pa, pb), ch in zip(DIM, choice):
        a, b = idx(*pa), idx(*pb)
        if ch == 0: ops += [(0, a), (1, b)]
        else: ops += [(1, a), (0, b)]; sg = -sg
    key = [o[0] * Ls + o[1] for o in ops]; inv = sum(1 for x in range(len(key)) for y in range(x + 1, len(key)) if key[x] > key[y])
    su = sum(1 << o[1] for o in ops if o[0] == 0); sd = sum(1 << o[1] for o in ops if o[0] == 1)
    psi0[pos[su] * nS + pos[sd]] += sg * (-1) ** inv
psi0 /= np.linalg.norm(psi0)
# Wilson f_M per configuration (definition: mp_measure.py), and observables
def ftab(M):
    pairs = []
    for i in range(Ls):
        for j in range(Ls):
            xi, yi, xj, yj = i % Lx, i // Lx, j % Lx, j // Lx; nx, ny = abs(xj - xi), abs(yj - yi)
            if nx + ny != M: continue
            sx, sy = (xj > xi) - (xj < xi), (yj > yi) - (yj < yi); ew = {}; npth = 0
            for mk_ in range(1 << (nx + ny)):
                if pc(mk_) != nx: continue
                npth += 1; x, y = xi, yi
                for st in range(nx + ny):
                    u0 = y * Lx + x
                    if (mk_ >> st) & 1: x += sx
                    else: y += sy
                    w = y * Lx + x; ew[(min(u0, w), max(u0, w))] = ew.get((min(u0, w), max(u0, w)), 0) + 1
            pairs.append((i, j, [(a, b, c / npth) for (a, b), c in ew.items()]))
    U_ = np.array([[(su >> s) & 1 for s in range(Ls)] for su in strs]); f = np.zeros((nS, nS))
    nu = U_[:, None, :].repeat(nS, 1); nd = U_[None, :, :].repeat(nS, 0); sz = 0.5 * (nu - nd)
    hole = (nu == 0) & (nd == 0); dbl = (nu == 1) & (nd == 1); Ssum = np.zeros((nS, nS)); C = np.zeros((nS, nS))
    for i, j, ed in pairs:
        m = hole[:, :, i] & dbl[:, :, j]
        if not m.any(): continue
        Ssum += m * sum(w * sz[:, :, a] * sz[:, :, b] for a, b, w in ed); C += m
    return np.where(C > 0, Ssum / np.maximum(C, 1), 0.0).ravel()
F = {M: ftab(M) for M in (3, 4)}
def obs(v):
    p = np.abs(v) ** 2; p = p / p.sum(); return np.array([p @ F[3], p @ F[4], p @ Dcnt / Ls])
def topk(v, K):
    out = np.zeros_like(v); k = np.argpartition(-np.abs(v), K)[:K]; out[k] = v[k]; return out
