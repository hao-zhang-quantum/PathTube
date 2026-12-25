#!/usr/bin/env python3
"""Rule A, truncation on qubits (delete every two-qubit gate that leaves the kept set), and the dense state-vector simulator on one GPU
(GPUSim) and the Pauli pairs (pauli_pairs) that all other files of rc/trunc and rc/waist use.

Quantity: circuit k of Google's quantum-echo set on n qubits (units/google_circ.py). C4(P1, P2) = <Z_m> after echo(P1), Z_m, echo(P2).
Off-diagonal value of a circuit: off = C4(no insertion) - mean over NP Pauli pairs of C4(P1, P2); the pairs are drawn in order from
default_rng(4242 + k), so a run with fewer pairs uses the first ones of a longer run.

Truncation to W qubits: residence r(q) = number of moments qubit q spends inside the measurement cone (grown forward through U_lo from
qm, since M = U_lo Z U_lo^dag) plus inside the butterfly cone (grown backward through U_hi from bf, since O = U_hi^dag X U_hi).
Keep the W qubits of largest residence (bf and qm always kept); every two-qubit gate with a qubit outside the kept set is removed from
every copy of U and U^dag (the convention of Google's Supplementary Information, III.C.5); the removed qubits then decouple and drop out.
The truncated circuit is evaluated exactly by a dense state vector with in-place CUDA kernels (no copies; W = 33 in complex64 is 64 GiB).

modes:  gate n k W              GPU (c128 and c64) vs google_circ.c4_exact on the truncated circuit, branches 0 and 1
        run  n W k0 k1          circuits k0..k1-1: one JSON line per circuit appended to OUT/vals.jsonl (C4 per branch, off, deleted
                                gates); a rerun appends again, it does not skip
        info n W                kept set and deleted-gate count for circuit 0
env: GZIP (18 to 36 qubits) or GCACHE (40 and 65 qubits) for the circuits, GPU (device), DT c64 | c128, NP (Pauli pairs, default 4), OUT;
     rc/units must be on PYTHONPATH"""
import os, sys, json, time, numpy as np
from google_circ import load, c4_exact, PX, PY, PZ

def pauli_pairs(n, k, npairs):
    g = np.random.default_rng(4242 + k); return [(g.integers(0, 4, n), g.integers(0, 4, n)) for _ in range(npairs)]

def residence(C):
    M, d, L, n = C["moments"], C["d"], len(C["moments"]), C["n"]; res = np.zeros(n); S = {C["qm"]}
    for t in range(d):
        for o in M[t]:
            if o[0] == "2q" and (o[2] in S or o[3] in S): S |= {o[2], o[3]}
        for q in S: res[q] += 1
    lo = set(S); S = set(C["bf"])
    for t in reversed(range(d, L)):
        for o in M[t]:
            if o[0] == "2q" and (o[2] in S or o[3] in S): S |= {o[2], o[3]}
        for q in S: res[q] += 1
    return lo, set(S), res

def truncate(C, W):
    """-> truncated circuit dict (qubits relabelled 0..W-1 in original order), kept original qubits, removed 2q gates of U"""
    lo, hi, res = residence(C); n = C["n"]; must = set(C["bf"]) | {C["qm"]}
    order = sorted(range(n), key=lambda q: (q not in must, -res[q], q)); K = sorted(order[:min(W, n)])
    ix = {q: i for i, q in enumerate(K)}; mom = []; removed = 0
    for m in C["moments"]:
        ops = []
        for o in m:
            if o[0] == "1q":
                if o[2] in ix: ops.append(("1q", o[1], ix[o[2]]))
            elif o[2] in ix and o[3] in ix: ops.append(("2q", o[1], ix[o[2]], ix[o[3]]))
            else: removed += 1
        mom.append(ops)
    T = dict(C); T.update(n=len(K), moments=mom, bf=[ix[q] for q in C["bf"]], qm=ix[C["qm"]], kept=K)
    return T, K, removed

KSRC = r"""
#include <cupy/complex.cuh>
typedef complex<REAL> cx;
extern "C" __global__ void k1(cx* v, const cx* G, long long nh, int q) {
  long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x; if (i >= nh) return;
  long long i0 = ((i >> q) << (q + 1)) | (i & ((1LL << q) - 1)), i1 = i0 | (1LL << q);
  cx a0 = v[i0], a1 = v[i1]; v[i0] = G[0] * a0 + G[1] * a1; v[i1] = G[2] * a0 + G[3] * a1; }
extern "C" __global__ void k2(cx* v, const cx* G, long long nq, int a, int b) {
  long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x; if (i >= nq) return;
  int lo = a < b ? a : b, hi = a < b ? b : a; long long x = i;
  x = ((x >> lo) << (lo + 1)) | (x & ((1LL << lo) - 1)); x = ((x >> hi) << (hi + 1)) | (x & ((1LL << hi) - 1));
  long long ia = 1LL << a, ib = 1LL << b; long long j[4] = {x, x | ib, x | ia, x | ia | ib};
  cx s[4] = {v[j[0]], v[j[1]], v[j[2]], v[j[3]]};
  for (int r = 0; r < 4; r++) v[j[r]] = G[4 * r] * s[0] + G[4 * r + 1] * s[1] + G[4 * r + 2] * s[2] + G[4 * r + 3] * s[3]; }
extern "C" __global__ void zexp(const cx* v, long long N, int qm, double* out) {
  double acc = 0.0;
  for (long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x; i < N; i += (long long)blockDim.x * gridDim.x) {
    double p = (double)norm(v[i]); acc += ((i >> qm) & 1) ? -p : p; }
  atomicAdd(out, acc); }
"""

class GPUSim:
    def __init__(self, dev, dt):
        import cupy as cp; self.cp = cp; cp.cuda.Device(int(dev)).use()
        self.dt = np.complex64 if dt == "c64" else np.complex128
        mod = cp.RawModule(code=KSRC.replace("REAL", "float" if dt == "c64" else "double"))
        self.k1, self.k2, self.kz = mod.get_function("k1"), mod.get_function("k2"), mod.get_function("zexp"); self.cache = {}
    def mat(self, G, dag):
        key = (id(G), dag)
        if key not in self.cache: self.cache[key] = (G, self.cp.asarray(np.ascontiguousarray((G.conj().T if dag else G).ravel()).astype(self.dt)))
        return self.cache[key][1]
    def ap(self, v, n, op, dag=False):
        B = 256
        if op[0] == "1q":
            nh = 1 << (n - 1); self.k1(((nh + B - 1) // B,), (B,), (v, self.mat(op[1], dag), np.int64(nh), np.int32(op[2])))
        else:
            nq = 1 << (n - 2); self.k2(((nq + B - 1) // B,), (B,), (v, self.mat(op[1], dag), np.int64(nq), np.int32(op[2]), np.int32(op[3])))
    def moments(self, v, C, lo, hi, dag):
        rng = range(lo, hi)
        for mi in (reversed(rng) if dag else rng):
            ops = C["moments"][mi]
            for op in (reversed(ops) if dag else ops): self.ap(v, C["n"], op, dag)
    def pauli(self, v, C, P):
        if P is None: return
        for q, p in enumerate(P):
            if p: self.ap(v, C["n"], ("1q", (PX, PY, PZ)[p - 1], q))
    def fused(self, C, lo, hi):
        """ops of moments lo..hi-1 in application order, each 1q gate multiplied into the next 2q gate on its qubit when the
        next moment that touches the qubit is that 2q gate (G2 @ kron(G1a, G1b), a = high bit); fewer full-vector passes"""
        key = (id(C), lo, hi)
        if key in self.cache: return self.cache[key][1]
        pend = {}; out = []                                           # pend[q] = 1q matrix waiting on qubit q
        for mi in range(lo, hi):
            for op in C["moments"][mi]:
                if op[0] == "1q": pend[op[2]] = op[1] @ pend[op[2]] if op[2] in pend else op[1]
                else:
                    a, b = op[2], op[3]; I = np.eye(2)
                    G = op[1] @ np.kron(pend.pop(a, I), pend.pop(b, I)); out.append(("2q", G, a, b))
        out += [("1q", G, q) for q, G in sorted(pend.items())]
        self.cache[key] = (C, out); return out
    def run_ops(self, v, n, ops, dag):
        for op in (reversed(ops) if dag else ops): self.ap(v, n, op, dag)
    def echo(self, v, C, P):
        d, L, n = C["d"], len(C["moments"]), C["n"]; flo, fhi = self.fused(C, 0, d), self.fused(C, d, L)
        self.run_ops(v, n, flo, False); self.pauli(v, C, P); self.run_ops(v, n, fhi, False)
        for q in C["bf"]: self.ap(v, n, ("1q", PX, q))
        self.run_ops(v, n, fhi, True); self.pauli(v, C, P); self.run_ops(v, n, flo, True)
    def c4(self, C, P1=None, P2=None):
        cp = self.cp; n = C["n"]; v = cp.zeros(1 << n, self.dt); v[0] = 1
        self.echo(v, C, P1); self.ap(v, n, ("1q", PZ, C["qm"])); self.echo(v, C, P2)
        out = cp.zeros(1, np.float64); self.kz((1024,), (256,), (v, np.int64(1 << n), np.int32(C["qm"]), out))
        val = float(out.get()[0]); del v; cp.get_default_memory_pool().free_all_blocks(); return val

def restrict(P, K): return None if P is None else np.asarray(P)[K]

if __name__ == "__main__":
    mode = sys.argv[1]; out = os.environ.get("OUT", "."); NP = int(os.environ.get("NP", 4)); t0 = time.time()
    if mode == "info":
        n, W = int(sys.argv[2]), int(sys.argv[3]); C = load(n, 0); T, K, rem = truncate(C, W)
        print(f"{n}q W {W}: kept {len(K)} qubits, removed 2q gates {rem} of {sum(o[0] == '2q' for m in C['moments'] for o in m)}; kept {K}"); sys.exit(0)
    if mode == "gate":
        n, k, W = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); C = load(n, k); T, K, rem = truncate(C, W)
        for br, (P1, P2) in enumerate([(None, None)] + pauli_pairs(n, k, 1)):
            ref = c4_exact(T, restrict(P1, K), restrict(P2, K))
            for dt in ("c128", "c64"):
                g = GPUSim(os.environ.get("GPU", "0"), dt).c4(T, restrict(P1, K), restrict(P2, K))
                print(f"G1 {n}q k {k} W {W} (removed {rem}) br {br} {dt}: GPU {g:+.12f}  c4_exact {ref:+.12f}  |diff| {abs(g - ref):.2e}", flush=True)
        print(f"@@GATE_DONE@@ {time.time() - t0:.0f} s", flush=True); sys.exit(0)
    n, W, k0, k1 = (int(x) for x in sys.argv[2:6]); sim = GPUSim(os.environ.get("GPU", "0"), os.environ.get("DT", "c64"))
    for k in range(k0, k1):
        t1 = time.time(); C = load(n, k); T, K, rem = truncate(C, W)
        vals = [sim.c4(T)] + [sim.c4(T, restrict(P1, K), restrict(P2, K)) for P1, P2 in pauli_pairs(n, k, NP)]
        rec = dict(n=n, W=W, k=k, NP=NP, dt=os.environ.get("DT", "c64"), removed=rem, kept=len(K), c4=vals,
                   off=vals[0] - float(np.mean(vals[1:])), off2=vals[0] - float(np.mean(vals[1:3])), sec=round(time.time() - t1, 1))
        with open(os.path.join(out, "vals.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{n}q W {W} k {k}: removed {rem}, off {rec['off']:+.6f} (2 pairs {rec['off2']:+.6f}), {rec['sec']} s", flush=True)
    print(f"@@DONE@@ {n} {W} {k0} {k1} {time.time() - t0:.0f} s", flush=True)
