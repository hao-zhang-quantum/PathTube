#!/usr/bin/env python3
"""Gate for MpiComm.exchange_parts on one machine, without mpi4py: P threads stand in for the ranks through queues (sendrecv, Sendrecv,
allreduce MAX), every rank's state is random with a skewed destination split (rank P-1 sends nothing to rank 0, so empty parts are
exercised), and two paths are compared: host arrays sorted by destination, then exchange, and the streamed one that State.reshard uses.
Pass = every rank's key and amp arrays identical bit for bit. Also prints the traced host peak of both paths (numpy reports to tracemalloc),
which is the point of exchange_parts. Not part of run_gates.sh. usage: gate_exchange_fake.py [P (4)] [entries per rank (2000000)]"""
import os, sys, mmap, queue, threading, tracemalloc, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sparse_comm

class Dev:
    """the device: arrays in anonymous mmap, which tracemalloc does not see, so the traced peak is the host's alone"""
    @staticmethod
    def empty(n, dtype): dt = np.dtype(dtype); return np.frombuffer(mmap.mmap(-1, max(1, n * dt.itemsize)), dtype=dt, count=n)
    @staticmethod
    def asarray(x): y = Dev.empty(x.size, x.dtype); y[...] = x; return y
class FakeMPI:
    MAX = "max"
class FakeC:
    def __init__(self, rank, net): self.rank, self.net = rank, net
    def sendrecv(self, obj, dest, source): self.net.q[(self.rank, dest)].put(obj); return self.net.q[(source, self.rank)].get(timeout=60)
    def Sendrecv(self, sendbuf, dest, st, recvbuf, source, rt):
        self.net.q[(self.rank, dest)].put(np.array(sendbuf)); y = self.net.q[(source, self.rank)].get(timeout=60); recvbuf[...] = y
    def allreduce(self, x, op):
        self.net.v[self.rank] = x; self.net.b.wait(60); m = max(self.net.v); self.net.b.wait(60); return m
class Net:
    def __init__(self, P): self.q = {(a, b): queue.Queue() for a in range(P) for b in range(P)}; self.v = [0] * P; self.b = threading.Barrier(P)

def comm(rank, P, net):
    c = object.__new__(sparse_comm.MpiComm); c.MPI, c.c, c.rank, c.size = FakeMPI, FakeC(rank, net), rank, P
    return c

def state(rank, P, n):
    g = np.random.default_rng(100 + rank); key = g.integers(0, 1 << 40, n, dtype=np.int64); amp = (g.standard_normal(n) + 1j * g.standard_normal(n)).astype(np.complex64)
    dest = np.minimum(g.geometric(0.35, n) - 1, P - 1).astype(np.int32)       # skewed: rank 0 gets the most
    if rank == P - 1 and P > 1: dest[dest == 0] = 1
    return Dev.asarray(key), Dev.asarray(amp), Dev.asarray(dest)

def old_path(c, key, amp, dest, P):
    cnt = np.bincount(dest, minlength=P)[:P].astype(np.int64); off = np.r_[0, np.cumsum(cnt)]; n = key.size
    hk = np.empty(n, dtype=np.int64); ha = np.empty(n, dtype=amp.dtype)
    for p in range(P):
        if cnt[p]: idx = np.flatnonzero(dest == p); hk[off[p]:off[p + 1]] = key[idx]; ha[off[p]:off[p + 1]] = amp[idx]
    del key, amp; return c.exchange(Dev, [hk, ha], off)

def new_path(c, key, amp, dest, P):
    cnt = np.bincount(dest, minlength=P)[:P].astype(np.int64); box = {"k": key, "a": amp, "d": dest}; del key, amp, dest
    def part(p): idx = np.flatnonzero(box["d"] == p); return box["k"][idx], box["a"][idx]     # the gather lands on the host, as to_host does
    def drop(): box.clear()
    return c.exchange_parts(Dev, part, cnt, drop)

def run(path, P, n):
    net, out, err = Net(P), [None] * P, []
    st = [state(r, P, n) for r in range(P)]       # made before tracing: the random draws pass through complex128 temporaries
    def rank(r):
        try:
            k, a, d = st[r]; st[r] = None; out[r] = path(comm(r, P, net), k, a, d, P); del k, a, d
        except Exception as e: err.append((r, repr(e))); net.b.abort()
    tracemalloc.start(); tracemalloc.reset_peak(); base = tracemalloc.get_traced_memory()[0]
    th = [threading.Thread(target=rank, args=(r,)) for r in range(P)]; [t.start() for t in th]; [t.join() for t in th]
    peak = tracemalloc.get_traced_memory()[1] - base; tracemalloc.stop()
    if err: raise SystemExit(f"rank error {err}")
    return out, peak

if __name__ == "__main__":
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 4; n = int(sys.argv[2]) if len(sys.argv) > 2 else 2_000_000
    o1, p1 = run(old_path, P, n); o2, p2 = run(new_path, P, n); ok = True
    for r in range(P):
        same = o1[r][0].dtype == o2[r][0].dtype and o1[r][1].dtype == o2[r][1].dtype and np.array_equal(o1[r][0], o2[r][0]) and np.array_equal(o1[r][1].view(np.uint64), o2[r][1].view(np.uint64))
        print(f"  rank {r}: received {o1[r][0].size} / {o2[r][0].size} entries, identical {same}"); ok &= same
    tot = sum(o[0].size for o in o1); print(f"  {P} ranks x {n} entries (c64, 16 B each): host peak (device arrays untraced) old {p1 / 1e6:.0f} MB = {p1 / max(1, 16 * P * n):.2f} x state, streamed {p2 / 1e6:.0f} MB = {p2 / max(1, 16 * P * n):.2f} x state; entries conserved {tot == P * n}")
    ok &= tot == P * n; print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
