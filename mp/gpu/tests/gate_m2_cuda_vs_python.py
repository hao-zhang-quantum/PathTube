#!/usr/bin/env python3
"""Gate M2 of the plaquette feature: the CUDA engine (mp/gpu, mpgpu) against the Python sparse reference (mp/ref/mp2_engine.py), 4x4, both
from the same GENERIC state: random amplitudes on random sector configurations, so the node rdms have no (near-)degenerate eigenvalues
and the cuts have no ties. (A product of singlets has degenerate rdms and massively tied amplitudes, which makes the K-cut depend on the
implementation's order.) Three steps of dt = 0.02 with midcap and top-K. run_gates.sh runs prep, then mpgpu, then compare.
  prep:    python gate_m2_cuda_vs_python.py prep DIR [nconf K midcap seed]  -> DIR/init.bin (for INIT=file:), DIR/py_s{1,2,3}.npy
           (defaults 3000 1000 2000 11)
  compare: python gate_m2_cuda_vs_python.py compare DIR PREFIX          -> per step 1 - |<py|gpu>| (and max |d<f>| when the Wilson tables
           are in FTAB_DIR), PASS if < 1e-10; plus n_d and M_s from the node rdms of the GPU dump (mp/tools/measure_ms.py) against the
           values of the dense vector, PASS if < 1e-12."""
import os, sys, numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.join(HERE, "..", "..", "tools"); sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ref"))
from frame4x4 import Frame, PARTS, Lx, Ly, Ls, N, bonds, DIM
from mp_nodes import NodeSet
from mp2_engine import MPEngine
from mpgpu_read import read_dump
from mp_evolve import select, select_q
part = "plaq"; fr = Frame(PARTS[part]); ns = NodeSet(Lx, Ly, PARTS[part], bonds); strs = fr.bm.strs; nS = strs.size
pos = {int(s): k for k, s in enumerate(strs)}; pc = lambda v: bin(int(v)).count("1"); U = 8.0
r, c, v = [], [], []
for k, s in enumerate(strs):
    s = int(s)
    for a, b in bonds:
        for i, j in ((a, b), (b, a)):
            if (s >> j) & 1 and not (s >> i) & 1:
                lo, hi = min(i, j), max(i, j); sg = (-1) ** pc(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)))
                r.append(pos[s ^ (1 << j) ^ (1 << i)]); c.append(k); v.append(-1.0 * sg)
Tm = sp.csr_matrix((v, (r, c)), shape=(nS, nS)); TmT = Tm.T.tocsr()
occ = ((strs[:, None] >> np.arange(Ls)) & 1).astype(np.float64); Dm = occ @ occ.T
applyH = lambda P: Tm @ P + (TmT @ P.T).T + U * Dm * P
P0 = np.zeros(nS * nS, complex); nd_ = len(DIM)
for cfg in range(1 << nd_):
    ops = [0, Ls + 12]; sg = 1.0
    for k, (i, j) in enumerate(DIM):
        if ((cfg >> k) & 1) == 0: ops += [i, Ls + j]
        else: ops += [Ls + i, j]; sg = -sg
    inv = sum(1 for x in range(len(ops)) for y in range(x + 1, len(ops)) if ops[x] > ops[y]); sg *= (-1) ** inv
    su = sum(1 << o for o in ops if o < Ls); sd = sum(1 << (o - Ls) for o in ops if o >= Ls)
    P0[pos[su] * nS + pos[sd]] = sg * 2 ** (-0.5 * nd_)

def dense_step(P, dt, cap, K):
    Ws = fr.rdm_bases(P.ravel() * fr.sign)
    def capt(term):
        a = term.ravel() * fr.sign; chi = fr.rotate(a, Ws); keep = select_q(np.abs(chi), cap); t = np.zeros_like(chi); t[keep] = chi[keep]
        return (fr.rotate(t, Ws, inverse=True) * fr.sign).reshape(nS, nS)
    out, term = P.copy(), P; n0 = np.linalg.norm(P)
    for k in range(1, 80):
        term = applyH(term) * (-1j * dt / k); term = capt(term); out += term
        if np.linalg.norm(term) < 1e-13 * n0: break
    a = out.ravel() * fr.sign; W2 = fr.rdm_bases(a); chi = fr.rotate(a, W2); keep = select_q(np.abs(chi), K)
    t = np.zeros_like(chi); t[keep] = chi[keep]; b = fr.rotate(t, W2, inverse=True) * fr.sign
    return (b / np.linalg.norm(b)).reshape(nS, nS)
def entry_of(keys):
    L = ns.unpack(keys); o = np.zeros(keys.size, np.int64)
    for cc in range(len(ns.nodes)): o |= fr.bm.occbits[cc][L[:, cc]]
    return fr.bm.rank[o & ((1 << Ls) - 1)] * nS + fr.bm.rank[o >> Ls]
def to_dense(eng, keys, amps):
    chi = np.zeros(nS * nS, complex); chi[entry_of(keys)] = amps; return fr.rotate(chi, eng.W, inverse=True) * fr.sign

mode, D = sys.argv[1], sys.argv[2]; os.makedirs(D, exist_ok=True)
tdir = os.environ.get("FTAB_DIR", "."); F = {M: np.load(os.path.join(tdir, f"ftab64_4x4_N{N}_M{M}.npy")) for M in (3, 4, 5, 6) if os.path.exists(os.path.join(tdir, f"ftab64_4x4_N{N}_M{M}.npy"))}
from mp_measure import doublon_density
NDV = doublon_density(Lx, Ly, strs)                                     # per (up, dn) sector entry: number of doublons / Ls
if mode == "prep":
    a = sys.argv[3:]; nconf, K, cap, seed = (int(float(a[0])), int(float(a[1])), int(float(a[2])), int(a[3])) if a else (3000, 1000, 2000, 11)
    rng = np.random.default_rng(seed); ent = rng.choice(nS * nS, nconf, replace=False)
    P = np.zeros(nS * nS, complex); P[ent] = rng.normal(size=nconf) + 1j * rng.normal(size=nconf); P /= np.linalg.norm(P)
    a0 = P * fr.sign; nz = np.flatnonzero(a0); kk = ns.pack(fr.L[nz].astype(np.int64)); o = np.argsort(kk); keys, amps = kk[o], a0[nz][o]
    with open(os.path.join(D, "init.bin"), "wb") as f: f.write(np.int64(keys.size).tobytes()); f.write(keys.astype(np.uint64).tobytes()); f.write(amps.astype(np.complex128).tobytes())
    eng = MPEngine(ns, U)
    for s in range(1, 4):
        keys, amps, lost, _ = eng.step(keys, amps, 0.02, K, cap); np.save(os.path.join(D, f"py_s{s}.npy"), to_dense(eng, keys, amps))
        print(f"py step {s}: kept {keys.size} lost {lost:.6e}", flush=True)
else:
    pre = sys.argv[3]; ok = True
    class E: pass
    for s in range(1, 4):
        k, a, W = read_dump(f"{pre}_s{s:04d}.bin"); e = E(); e.W = W; ds = to_dense(e, k, a); dp = np.load(os.path.join(D, f"py_s{s}.npy"))
        inf = 1 - abs(np.vdot(dp, ds)) / np.linalg.norm(dp) / np.linalg.norm(ds); pd, ps = np.abs(dp) ** 2, np.abs(ds) ** 2
        df = max([abs(float(pd @ F[M]) / pd.sum() - float(ps @ F[M]) / ps.sum()) for M in F] or [0.0])
        print(f"step {s}: gpu kept {k.size}, 1 - |<py|gpu>| = {inf:.2e} (margin {1e-10 - inf:.2e}), max |d<f>| = {df:.2e} ({len(F)} tables)", flush=True); ok &= inf < 1e-10 and df < 1e-10
    import subprocess, tempfile                                       # n_d: rdm tool on the GPU dumps vs the dense vector
    with tempfile.NamedTemporaryFile(suffix='.tsv') as tf:
        subprocess.run([sys.executable, os.path.join(TOOLS, 'measure_ms.py'), '4', '4', pre, '0.02', tf.name], check=True, capture_output=True,
                       env=dict(os.environ, PART=';'.join(','.join(str(x) for x in c) for c in PARTS[part])))
        rows = {round(float(l.split()[0]) / 0.02): (float(l.split()[2]), float(l.split()[3])) for l in open(tf.name) if not l.startswith('#')}
    # dense M_s: entry = (up string) * nS + (down string) (entry_of, prep); eps = +1 on x + y even, site s = y Lx + x (measure_ms convention)
    eps = np.array([1.0 if (s % Lx + s // Lx) % 2 == 0 else -1.0 for s in range(Ls)]); se = occ @ eps; MSV = (se[:, None] - se[None, :]).ravel() / Ls
    for s in range(1, 4):
        k, a, W = read_dump(f"{pre}_s{s:04d}.bin"); e = E(); e.W = W; ps = np.abs(to_dense(e, k, a)) ** 2; nd_dense = float(ps @ NDV.ravel()) / ps.sum()
        ms_dense = float(ps @ MSV) / ps.sum(); (ms, nd) = rows[s]; dn = abs(nd - nd_dense); dm = abs(ms - ms_dense)
        print(f"step {s}: n_d rdm tool {nd:.12f} dense {nd_dense:.12f} diff {dn:.2e} (margin {1e-12 - dn:.2e}); M_s rdm tool {ms:+.12f} dense {ms_dense:+.12f} "
              f"diff {dm:.2e} (margin {1e-12 - dm:.2e}; up/down swapped would differ by {2 * abs(ms_dense):.2e})", flush=True)
        ok &= dn < 1e-12 and dm < 1e-12 and 2 * abs(ms_dense) > 1e-6         # the last: the state must be able to tell an up/down swap
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
