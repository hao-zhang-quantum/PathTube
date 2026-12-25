#!/usr/bin/env python3
"""Gate fusion for the hourglass engines: fewer passes over a dense block. A dense pass costs one full read and write of the 2^k block per
kernel, and the unfused op list of a Google circuit half is about 480 kernels (every 1q gate is its own pass). fuse() merges the op list
into groups of at most K qubits, each applied by one kernel with a 2^K x 2^K matrix; the pass count drops to about #2q gates / 2 (K = 4).
The engines switch it on with the environment variable FUSE=K (0 = off, the default; the 65-qubit runs use 5).
Greedy with open groups: open groups have disjoint qubit sets, so they commute; a new gate merges every open group it touches when the
union stays <= K, otherwise those groups are emitted first and the gate opens a new group. Order is preserved on every qubit.
Matrix convention of a group: bit t of the row/column index <-> qubit qs[t], qs sorted ascending (LSB first).
Gate conventions of hg_gpu: 1q G on (bit j); 2q G with index 2 bit(a) + bit(b) for o = ("2q", G, a, b), i.e. LSB-first list [b, a].
usage: python hg_fuse.py     numpy self-test: fused = unfused on a random circuit (no GPU)"""
import numpy as np

def embed(U, src, dst):
    """U acting on qubits src (LSB-first list) -> matrix on dst (sorted, superset of src), identity on dst - src"""
    D = 1 << len(dst); pos = [dst.index(q) for q in src]; s = np.arange(D)
    sub = np.zeros(D, dtype=np.int64)
    for t, p in enumerate(pos): sub |= ((s >> p) & 1) << t
    mask = sum(1 << p for p in pos); rest = s & ~mask
    E = np.where(rest[:, None] == rest[None, :], U[sub[:, None], sub[None, :]], 0)
    return E.astype(np.complex128)

def flat(ops, dag):
    """op list (moments of ("1q", G, j) / ("2q", G, a, b)) -> sequence of (LSB-first qubit list, matrix) in application order"""
    seq = []
    for mm in (reversed(ops) if dag else ops):
        for o in (reversed(mm) if dag else mm):
            G = np.asarray(o[1], dtype=np.complex128); G = G.conj().T if dag else G
            seq.append(([o[2]], G) if o[0] == "1q" else ([o[3], o[2]], G))
    return seq

def fuse(seq, K=4):
    """-> list of (sorted qubit tuple, 2^len x 2^len complex128 matrix), in application order"""
    out, open_ = [], []                                   # open_: list of [qs (sorted list), U]
    for gq, G in seq:
        touch = [g for g in open_ if set(g[0]) & set(gq)]
        union = sorted(set(gq).union(*[set(g[0]) for g in touch]))
        if len(union) > K:                                # emit what the gate touches, then the gate opens its own group
            for g in touch: out.append((tuple(g[0]), g[1])); open_.remove(g)
            touch, union = [], sorted(gq)
        U = np.eye(1 << len(union), dtype=np.complex128)
        for g in touch: U = embed(g[1], g[0], union) @ U; open_.remove(g)   # disjoint, commuting: any order
        U = embed(G, gq, union) @ U; open_.append([union, U])
    out += [(tuple(g[0]), g[1]) for g in open_]
    return out

def ksrc(Kmax=5):
    """CUDA source: gk{f,d}{K}(v, G, qs, n): one thread per 2^K-amplitude group, n = 2^(k - K), qs sorted ascending on the device"""
    src = [r'''#include <cupy/complex.cuh>
template<typename T, int K> __device__ void gk(complex<T>* v, const complex<T>* G, const int* qs, long long n) {
    const int D = 1 << K; __shared__ __align__(16) T sRaw[2 * D * D]; complex<T>* sG = reinterpret_cast<complex<T>*>(sRaw);
    for (int t = threadIdx.x; t < D * D; t += blockDim.x) sG[t] = G[t];
    __syncthreads();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (i >= n) return;
    int q[K]; for (int t = 0; t < K; t++) q[t] = qs[t];
    long long b = i; for (int t = 0; t < K; t++) b = ((b >> q[t]) << (q[t] + 1)) | (b & ((1LL << q[t]) - 1));
    complex<T> x[D];
    for (int r = 0; r < D; r++) { long long o = 0; for (int t = 0; t < K; t++) if (r >> t & 1) o |= 1LL << q[t]; x[r] = v[b | o]; }
    for (int r = 0; r < D; r++) { complex<T> s = 0; for (int c = 0; c < D; c++) s += sG[r * D + c] * x[c];
        long long o = 0; for (int t = 0; t < K; t++) if (r >> t & 1) o |= 1LL << q[t]; v[b | o] = s; } }
extern "C" {''']
    for K in range(1, Kmax + 1):
        for s, T in (("f", "float"), ("d", "double")):
            src.append(f"__global__ void gk{s}{K}(complex<{T}>* v, const complex<{T}>* G, const int* qs, long long n) {{ gk<{T}, {K}>(v, G, qs, n); }}")
    return "\n".join(src + ["}"])

class Fused:
    """device-side fused op lists, cached per (op list, direction); apply(v, ops, k, dag) replaces Gates.run"""
    def __init__(self, xp, dtype, K=4):
        self.xp, self.dt, self.K = xp, dtype, K; self.cache = {}
        mod = xp.RawModule(code=ksrc(K), options=("--std=c++17",)); s = "f" if dtype == np.complex64 else "d"
        self.fn = {k: mod.get_function(f"gk{s}{k}") for k in range(1, K + 1)}
    def plan(self, ops, dag):
        key = (id(ops), dag)
        if key not in self.cache:
            fz = fuse(flat(ops, dag), self.K)
            self.cache[key] = (ops, [(len(qs), self.xp.asarray(np.array(qs, dtype=np.int32)), self.xp.asarray(U, dtype=self.dt)) for qs, U in fz])
        return self.cache[key][1]
    def apply(self, v, ops, k, dag):
        for nq, qs, U in self.plan(ops, dag):
            n = 1 << (k - nq); self.fn[nq](((n + 127) // 128,), (128,), (v, U, qs, np.int64(n)), shared_mem=0)

def check(n=12, depth=8, K=4, seed=0):
    """numpy self-test: fused product == unfused product on a random layered circuit (no GPU needed)"""
    g = np.random.default_rng(seed)
    def ru(d): q, _ = np.linalg.qr(g.normal(size=(d, d)) + 1j * g.normal(size=(d, d))); return q
    ops = []
    for d in range(depth):
        ops.append([("1q", ru(2), j) for j in range(n)])
        perm = g.permutation(n); ops.append([("2q", ru(4), int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(n // 2)])
    def apply(v, qs, U):                                   # qs LSB-first list, U on those bits
        k = len(qs); T = v.reshape([2] * n)                # axis a <-> bit n-1-a
        ax = [n - 1 - q for q in reversed(qs)]             # MSB-first axes of U's index
        T = np.moveaxis(T, ax, range(k)).reshape(1 << k, -1); T = (U @ T).reshape([2] * n)
        return np.moveaxis(T, range(k), ax).reshape(-1)
    v0 = g.normal(size=1 << n) + 1j * g.normal(size=1 << n)
    for dag in (False, True):
        a = v0.copy(); b = v0.copy()
        for qs, U in flat(ops, dag): a = apply(a, qs, U)
        fz = fuse(flat(ops, dag), K)
        for qs, U in fz: b = apply(b, list(qs), U)
        print(f"dag {dag}: unfused {len(flat(ops, dag))} ops, fused {len(fz)} groups (K {K}), max diff {np.abs(a - b).max():.2e}")

if __name__ == "__main__":
    check()
