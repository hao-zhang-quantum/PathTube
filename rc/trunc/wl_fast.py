#!/usr/bin/env python3
"""Echo correlators C4 with W kept worldlines, by one direct state vector per value: the fast route for W <= 33 on an 80 GB GPU.

The estimator is that of wl21.c4_wl. W of the n worldlines stay quantum; every two-qubit gate between a kept and a dropped worldline
is replaced by a random sign field on the kept one (one "sign table" per seed). One value is <Z> after the whole gate sequence

    lo, P1, hi, X, hi^, P1, lo^,  Z,  lo, P2, hi, X, hi^, P2, lo^        applied to |0...0>,

where lo and hi are the two halves of the circuit, ^ is the adjoint, X the butterfly operator, Z the measured operator and P1, P2 random
Pauli strings (absent in branch 0). C4_off = C4(branch 0) - mean of C4(branches 1 .. NP).

What makes it fast: the sequence is treated as one list of gates and compiled before it runs.
  * Gates are fused into groups of at most K qubits, and each group is one pass over GPU memory. The groups are grown on the dependency
    graph of the whole sequence, so they also reach across P, X, Z and the turning points of the echoes. A 65-qubit value with W = 33
    takes about 190 passes at K = 4, against about 680 when each layer is fused by itself.
  * Bits are numbered in the order in which the gates first touch them, so the early passes only run on the part of the vector that is
    already nonzero.
The compilation changes the order of commuting operations only. Tests: tests/test_wl_fast.py (CPU).

usage:  python wl_fast.py plan  --kept LIST                                   passes per value for K = 4 and 5 (no GPU)
        python wl_fast.py bench --kept LIST                                   seconds per value for K = 4 and 5
        python wl_fast.py run   --kept LIST --circuits 0:50 --seeds 1000:1004 --out DIR [--part 0/4]
`run` appends one row per value to DIR/values_U.tsv (the columns of the waist engine, read by repro/65q_worldlines/readout.py) and skips the
values the file already holds; --part i/m takes the circuits whose index is i modulo m, for one process per GPU.
env: GCACHE (Google's circuits, see repro/65q_worldlines/fetch_data.sh). Memory: 8 bytes * 2^W (69 GB at W = 33), one GPU."""
import argparse, os, sys, time
import numpy as np
from google_circ import load, PX, PY, PZ
from trunc21 import pauli_pairs
from wl21 import Trunc
from hg_fuse import embed, ksrc

PAULI = (None, PX, PY, PZ)
# measured time of one pass over the full vector for a group of 1 .. 6 qubits, relative to 4 qubits (A100); steers the planner only
PASS_COST = {1: .8, 2: .8, 3: .85, 4: 1.0, 5: 1.5, 6: 3.2}


def gate_word(T, P1, P2):
    """The whole sequence of one value as [(qubits, matrix)] in application order, qubits least significant first, and the measured bit.
    T is a wl21.Trunc (kept worldlines with the random signs already in the gates); P1, P2 are Pauli strings or None."""
    def gates(ops): return [([o[2]], o[1]) if o[0] == "1q" else ([o[3], o[2]], o[1]) for o in ops]
    def adjoint(seq): return [(q, G.conj().T) for q, G in reversed(seq)]
    def paulis(P): return [([bit], PAULI[p]) for bit, p in T.pauli_bits(P)]
    lo, hi, X = gates(T.lo), gates(T.hi), [([bit], PX) for bit in T.xbits]
    word = []
    for echo, P in enumerate((P1, P2)):
        if echo: word.append(([T.zbit], PZ))
        word += lo + paulis(P) + hi + X + adjoint(hi) + paulis(P) + adjoint(lo)
    new = {}                                                # old bit -> new bit, in the order of first touch
    for qubits, _ in lo + hi:
        for q in qubits: new.setdefault(q, len(new))
    for q in range(T.W): new.setdefault(q, len(new))
    return [([new[q] for q in qubits], G) for qubits, G in word], new[T.zbit]


def plan_passes(word, K, W, trials=3, seed=0):
    """Fuse the word into passes: (cost, [(sorted qubits, gate indices, k)]), the pass acting on the first 2^k amplitudes.

    A gate is ready when every earlier gate that shares a qubit with it has been placed. From each ready gate a group is grown: all ready
    gates inside its qubits are taken, then the ready gate that adds the fewest qubits (ties at random), while the union has at most K
    qubits. The group with the most gates per unit cost becomes the next pass. The best of `trials` random runs is returned."""
    n = len(word); support = [frozenset(q) for q, _ in word]; rng = np.random.default_rng(seed)
    after = [[] for _ in range(n)]; waiting0 = [0] * n; last = {}
    for i, s in enumerate(support):
        for j in {last[q] for q in s if q in last}: after[j].append(i); waiting0[i] += 1
        for q in s: last[q] = i

    def grow(first, ready, waiting):
        qubits = set(support[first]); group = []; ready = set(ready); left = {}
        def take(i):
            group.append(i); ready.discard(i)
            for j in after[i]:
                left[j] = left.get(j, waiting[j]) - 1
                if left[j] == 0: ready.add(j)
        take(first)
        while True:
            inside = [i for i in ready if support[i] <= qubits]
            if inside:
                for i in inside: take(i)
                continue
            fits = [i for i in ready if len(support[i] | qubits) <= K]
            if not fits: return group, qubits, ready, left
            m = min(len(support[i] | qubits) for i in fits); fits = [i for i in fits if len(support[i] | qubits) == m]
            i = fits[rng.integers(len(fits))]; qubits |= support[i]; take(i)

    best = None
    for _ in range(trials):
        waiting = waiting0[:]; ready = {i for i in range(n) if waiting[i] == 0}; passes = []; total = 0.0; k = 0
        while ready:
            pick = None
            for first in ready:
                g = grow(first, ready, waiting)
                gain = sum(len(support[i]) == 2 for i in g[0]) + 0.2 * len(g[0]) + 0.5 * rng.random()
                reach = max(k, max(g[1]) + 1); gain /= PASS_COST[len(g[1])] * 2.0 ** (reach - W) + 1e-3
                if pick is None or gain > pick[0]: pick = (gain, g)
            group, qubits, ready, left = pick[1]
            for j, v in left.items(): waiting[j] = v
            k = max(k, max(qubits) + 1); total += PASS_COST[len(qubits)] * 2.0 ** (k - W); passes.append((sorted(qubits), group, k))
            if best and total >= best[0]: break             # already worse than the best run
        else:
            if best is None or total < best[0]: best = (total, passes)
    return best


def pass_matrices(word, passes):
    """[(qubits, 2^m x 2^m matrix, k)]: the product of the gates of every pass"""
    out = []
    for qubits, group, k in passes:
        U = np.eye(1 << len(qubits), dtype=np.complex128)
        for i in group: U = embed(np.asarray(word[i][1], complex), word[i][0], qubits) @ U
        out.append((qubits, U, k))
    return out


ZEXP = r"""#include <cupy/complex.cuh>
extern "C" __global__ void zexp(const complex<float>* v, long long N, int q, double* out) { double a = 0;
  for (long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x; i < N; i += (long long)blockDim.x * gridDim.x) {
    double p = (double)norm(v[i]); a += ((i >> q) & 1) ? -p : p; } atomicAdd(out, a); }"""


class Engine:
    """One GPU, one complex64 state vector of 2^W amplitudes. value() returns C4 of one branch and the number of passes."""
    def __init__(self, K=4, trials=3):
        import cupy as cp
        self.cp, self.K, self.trials, self.v, self.plans = cp, K, trials, None, {}
        fused = cp.RawModule(code=ksrc(5), options=("--std=c++17",))
        self.kernel = {m: fused.get_function(f"gkf{m}") for m in range(1, 6)}; self.zexp = cp.RawModule(code=ZEXP).get_function("zexp")

    def value(self, T, P1=None, P2=None):
        cp = self.cp; word, zbit = gate_word(T, P1, P2)
        layout = (self.K, tuple(tuple(q) for q, _ in word))   # the plan depends on where the gates act, not on their matrices
        if layout not in self.plans: self.plans[layout] = plan_passes(word, self.K, T.W, self.trials)[1]
        passes = pass_matrices(word, self.plans[layout])
        if self.v is None or self.v.size != 1 << T.W: self.v = None; self.v = cp.zeros(1 << T.W, np.complex64)
        v = self.v; v.fill(0); v[0] = 1
        for qubits, U, k in passes:
            m = len(qubits); n = 1 << (k - m)
            self.kernel[m](((n + 127) // 128,), (128,), (v, cp.asarray(U, np.complex64), cp.asarray(np.array(qubits, np.int32)), np.int64(n)), shared_mem=0)
        z = cp.zeros(1, np.float64); self.zexp((1024,), (256,), (v, np.int64(v.size), np.int32(zbit), z)); return float(z.get()[0]), len(passes)


def value_cpu(T, P1=None, P2=None, K=4):
    """the same compiled sequence in numpy, complex128 (small W; used by the test)"""
    word, zbit = gate_word(T, P1, P2); v = np.zeros(1 << T.W, complex); v[0] = 1
    for qubits, U, k in pass_matrices(word, plan_passes(word, K, T.W, 1)[1]):
        m = len(qubits); axes = [k - 1 - q for q in reversed(qubits)]
        t = np.moveaxis(v[:1 << k].reshape([2] * k), axes, range(m)); shape = t.shape
        v[:1 << k] = np.moveaxis((U @ t.reshape(1 << m, -1)).reshape(shape), range(m), axes).ravel()
    p = np.abs(v) ** 2; return float((p * (1 - 2 * ((np.arange(1 << T.W) >> zbit) & 1))).sum())


COLUMNS = "n W k seed branch F R U se X pairs seconds neg signs kept".split()


def run(a, kept):
    lo, hi = map(int, a.circuits.split(":")); s0, s1 = map(int, a.seeds.split(":")); part, parts = map(int, a.part.split("/"))
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, "values_U.tsv"); W = len(kept)
    head = f"# wl_fast n={a.n} W={W} NP={a.np} K={a.K} DTYPE=complex64 KEPT={','.join(map(str, kept))}"
    done = set()
    if os.path.exists(path) and os.path.getsize(path):
        lines = open(path).read().split("\n")
        if lines[0] != head: sys.exit(f"{path} was written with other settings:\n{lines[0]}\n{head}")
        if lines[-1]: sys.exit(f"{path} ends in an incomplete line; delete that line and run again")
        done = {tuple(int(x) for x in l.split("\t")[2:5]) for l in lines if l and l[0] != "#"}
    else:
        with open(path, "w") as f: f.write(head + "\n# " + "\t".join(COLUMNS) + "\n")
    engine = Engine(a.K)
    for k in range(lo, hi):
        todo = [(s, b) for s in range(s0, s1) for b in range(a.np + 1) if (k, s, b) not in done]
        if k % parts != part or not todo: continue
        start = time.time(); C = load(a.n, k); branches = [(None, None)] + pauli_pairs(a.n, k, a.np); T = seed = None
        for s, b in todo:
            t = time.time()
            if s != seed: T, seed = Trunc(C, W, s, K=kept, gsign=True), s
            u, _ = engine.value(T, *branches[b])
            row = [a.n, W, k, s, b, 1, 1, repr(u), 0, 0, 0, f"{time.time() - t:.2f}", 0, "gate", ",".join(map(str, kept))]
            with open(path, "a") as f: f.write("\t".join(map(str, row)) + "\n")
        print(f"circuit {k}: {len(todo)} values, {time.time() - start:.1f} s", flush=True)
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("plan", "bench", "run")); ap.add_argument("--n", type=int, default=65, help="qubits of the circuit set")
    ap.add_argument("--kept", required=True, help="kept worldlines, comma separated"); ap.add_argument("--circuits", default="0:50")
    ap.add_argument("--seeds", default="1000:1004", help="sign tables a:b"); ap.add_argument("--np", type=int, default=2, help="Pauli pairs per sign table")
    ap.add_argument("--K", type=int, default=4, help="largest fused group (4 is fastest on A100)")
    ap.add_argument("--part", default="0/1"); ap.add_argument("--out", default="."); a = ap.parse_args()
    kept = sorted(int(x) for x in a.kept.split(","))
    if a.mode == "run": return run(a, kept)
    k = int(a.circuits.split(":")[0]); T = Trunc(load(a.n, k), len(kept), 1000, K=kept, gsign=True)
    if a.mode == "plan":
        word, _ = gate_word(T, *pauli_pairs(a.n, k, 1)[0])
        for K in (4, 5):
            cost, passes = plan_passes(word, K, T.W)
            print(f"K = {K}: {len(word)} gates in {len(passes)} passes, equal to {sum(2.0 ** (p[2] - T.W) for p in passes):.1f} passes over the full vector")
    else:
        for K in (4, 5):
            engine = Engine(K); engine.value(T); t = time.time(); u, m = engine.value(T)
            print(f"K = {K}: {m} passes, {time.time() - t:.2f} s per value, C4 = {u:+.9f}", flush=True); del engine


if __name__ == "__main__": main()
