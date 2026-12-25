#!/usr/bin/env python3
"""Unit plans with relabelling for the sparse engine. Every two-qubit gate of Google's OTOC circuits is iSWAP-like, |G| a permutation with theta = pi/2: as
it stands it has operator entanglement 2 ebit, SWAP G has 0.975 ebit and operator Schmidt rank 2. G = SWAP (SWAP G). A SWAP between unit positions
only exchanges two tensor legs, so it is exact and free if the two qubits exchange their places in the bookkeeping: the amplitudes and the frames
do not change. A plan is the initial units plus one bit per two-qubit gate of U; on a cross-unit gate with bit 1 the engine applies SWAP G and the
two qubits exchange positions. A gate inside a unit stays as it is, whatever its bit. The sizes of the units never change. U^dag retraces the
same positions backwards (G^dag = (SWAP G)^dag SWAP), so uof at the start of moment i, maps[i], holds in both directions.
Shapes: those of rho_unit.py except sK, every bit 0; xK = the units of gK, every bit 1; rK = units and bits from a search, read from
$PT_PLANS/{n}_{graph}_rK.json; pK = the units of rK, every bit 0 (the control: what the search gives with no relabelling); nK = fewest cross-unit
gates at unit size <= K, every bit 0, labels from plain(), read from $PT_PLANS/{n}_{graph}_nK.json. A plan depends only on which pairs the gates
act on, in order; graph = md5 of that list, the same for all 50 circuits of the 40-qubit set.
usage: unit_plan.py search nq K steps [circuit]    writes rK
       unit_plan.py plain nq K steps [circuit]     writes nK; steps = 1.5e6 gives one cross count on all six seeds at 23-40q, K 10-14
env: GZIP, GCACHE, PT_PLANS (directory, created)"""
import os, re, sys, json, hashlib, numpy as np
from rho_unit import unit_schedule, units_of
SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
CS, CK = 0.975, 2.0                                                   # ebit of a cross-unit gate with its SWAP taken out, and as it stands

def graph_id(C): return hashlib.md5(json.dumps([[o[2], o[3]] for m in C["moments"] for o in m if o[0] == "2q"]).encode()).hexdigest()[:10]
def maps_of(C, U, bits):
    """maps[i] = {qubit: (unit, position)} at the start of moment i (i = 0 ... L), sw[i] = indices in moment i of the gates that give their SWAP away"""
    uof = {q: (i, j) for i, g in enumerate(U) for j, q in enumerate(g)}; maps, sw, ig = [], [], 0
    for mm in C["moments"]:
        new = dict(uof); s = set()
        for gi, o in enumerate(mm):
            if o[0] != "2q": continue
            a, b = o[2], o[3]
            if uof[a][0] != uof[b][0] and bits[ig]: s.add(gi); new[a], new[b] = uof[b], uof[a]
            ig += 1
        maps.append(uof); sw.append(s); uof = new
    maps.append(uof); return maps, sw
def plan(C, shape):
    """(units, maps, sw) of a shape, for every shape the sparse engine takes"""
    mt = re.fullmatch(r"([xrpn])(\d+)", shape); ng = sum(1 for m in C["moments"] for o in m if o[0] == "2q")
    if mt is None:
        UA, UB = unit_schedule(C, shape)
        if UA is not UB and any(a != b for a, b in zip(UA, UB)): raise ValueError("unit switching (sK) is not in the sparse engine")
        return (UA, *maps_of(C, UA, [0] * ng))
    if mt.group(1) == "x": U = units_of(C, "g" + mt.group(2)); return (U, *maps_of(C, U, [1] * ng))
    p = json.load(open(os.path.join(os.environ["PT_PLANS"], f"{C['n']}_{graph_id(C)}_{'n' if mt.group(1) == 'n' else 'r'}{mt.group(2)}.json")))
    L = p["labels"]; U = [sorted(q for q in range(C["n"]) if L[q] == l) for l in sorted(set(L), key=L.index)]; return (U, *maps_of(C, U, p["bits"] if mt.group(1) == "r" else [0] * ng))

def cost(L, A, B, b):
    p = L.copy(); c = 0.0; nx = 0
    for i in range(len(A)):
        x, y = A[i], B[i]
        if p[x] == p[y]: continue
        nx += 1
        if b[i]: c += CS; t = p[x]; p[x] = p[y]; p[y] = t
        else: c += CK
    return c, nx
def anneal(L0, b0, A, B, K, steps, seed, T0):
    """simulated annealing on the initial labels (exchange, move) and the bits; the labels and bits of the lowest cost seen"""
    np.random.seed(seed); n = len(L0); ng = len(A); L = L0.copy(); b = b0.copy(); cur = cost(L, A, B, b)[0]; bc = cur; bL = L.copy(); bb = b.copy()
    size = np.zeros(n + 1, dtype=np.int64)
    for l in L: size[l] += 1
    for t in range(steps):
        T = T0 * (1 - t / steps) + 1e-3; r = np.random.random()
        if r < 0.5:
            i = np.random.randint(ng); b[i] ^= 1; c = cost(L, A, B, b)[0]
            if c <= cur or np.random.random() < np.exp(-(c - cur) / T): cur = c
            else: b[i] ^= 1
        elif r < 0.85:
            x, y = np.random.randint(n), np.random.randint(n)
            if L[x] == L[y]: continue
            t2 = L[x]; L[x] = L[y]; L[y] = t2; c = cost(L, A, B, b)[0]
            if c <= cur or np.random.random() < np.exp(-(c - cur) / T): cur = c
            else: t2 = L[x]; L[x] = L[y]; L[y] = t2
        else:
            x, l = np.random.randint(n), L[np.random.randint(n)]; o = L[x]
            if l == o or size[l] >= K or size[o] == 1: continue
            L[x] = l; size[o] -= 1; size[l] += 1; c = cost(L, A, B, b)[0]
            if c <= cur or np.random.random() < np.exp(-(c - cur) / T): cur = c
            else: L[x] = o; size[o] += 1; size[l] -= 1
        if cur < bc: bc = cur; bL = L.copy(); bb = b.copy()
    return bc, bL, bb
def plain(n, A, B, K, steps, seed, T0):
    """simulated annealing on labels only, from random labels (exchange, move), no bits; (fewest cross-unit gates, labels). Unlike rho_unit._anneal it does not start from gK"""
    np.random.seed(seed); nl = n // K + 2; L = np.zeros(n, np.int64); p = np.random.permutation(n)
    for i in range(n): L[p[i]] = i % nl
    size = np.bincount(L, minlength=n); cur = 0
    for i in range(len(A)): cur += L[A[i]] != L[B[i]]
    best = cur; bL = L.copy()
    for t in range(steps):
        T = T0 * (1 - t / steps) + 1e-3; x = np.random.randint(n)
        if np.random.random() < 0.5:
            y = np.random.randint(n)
            if L[x] == L[y]: continue
            lx, ly = L[x], L[y]; L[x], L[y] = ly, lx
        else:
            l = np.random.randint(nl); lx = L[x]; y = -1
            if l == lx or size[l] >= K: continue
            L[x] = l; ly = l
        c = 0
        for i in range(len(A)): c += L[A[i]] != L[B[i]]
        if c <= cur or np.random.random() < np.exp((cur - c) / T):
            cur = c
            if y < 0: size[lx] -= 1; size[ly] += 1
        else:
            if y >= 0: L[x], L[y] = lx, ly
            else: L[x] = lx
        if cur < best: best = cur; bL = L.copy()
    return best, bL
try:
    from numba import njit; cost, anneal, plain = njit(cost), njit(anneal), njit(plain)   # the search only; the engine reads the result
except ImportError: pass
def search(C, K, steps, seeds=range(6)):
    G = [(o[2], o[3]) for m in C["moments"] for o in m if o[0] == "2q"]; A = np.array([g[0] for g in G]); B = np.array([g[1] for g in G]); best = (1e9,)
    L0 = np.zeros(C["n"], dtype=np.int64)
    for i, u in enumerate(units_of(C, f"g{K}")):
        for q in u: L0[q] = i
    for s in seeds:
        for start in (0, 1):
            r = anneal(L0, np.full(len(A), start, dtype=np.int64), A, B, K, steps, s, 1.0)
            if r[0] < best[0]: best = r
    return best[1].tolist(), best[2].tolist(), float(best[0]), int(cost(best[1], A, B, best[2])[1])
if __name__ == "__main__":
    from google_circ import load
    nq, K, steps = int(sys.argv[2]), int(sys.argv[3]), int(float(sys.argv[4])); C = load(nq, int(sys.argv[5]) if len(sys.argv) > 5 else 0); d = os.environ["PT_PLANS"]; os.makedirs(d, exist_ok=True)
    if sys.argv[1] == "plain":
        G = [(o[2], o[3]) for m in C["moments"] for o in m if o[0] == "2q"]; A = np.array([g[0] for g in G]); B = np.array([g[1] for g in G])
        r = [plain(C["n"], A, B, K, steps, s, 1.5) for s in range(6)]; x, L = min(r, key=lambda t: t[0]); fn = os.path.join(d, f"{C['n']}_{graph_id(C)}_n{K}.json")
        json.dump(dict(labels=L.tolist(), cross=int(x), steps=steps), open(fn, "w")); print(fn, f"cross {x} on seeds {sorted(int(t[0]) for t in r)} units {sorted(np.bincount(L)[np.bincount(L) > 0].tolist(), reverse=True)}"); sys.exit()
    L, b, c, x = search(C, K, steps); fn = os.path.join(d, f"{C['n']}_{graph_id(C)}_r{K}.json")
    json.dump(dict(labels=L, bits=b, ebit=c, cross=x, steps=steps), open(fn, "w")); print(fn, f"ebit {c:.1f} cross {x} units {sorted(np.bincount(L).tolist())}")
