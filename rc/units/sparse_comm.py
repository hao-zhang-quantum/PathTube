#!/usr/bin/env python3
"""Communication for rho_unit_sparse: rank, size, allreduce (sum of a host array), bcast (host array from a root rank, default 0), exchange (arrays per
destination -> everything received), through one small interface so the engine does not know the backend.
ShmComm: processes of one node, through files in SPARSE_SHM (default /dev/shm) and a barrier, for nodes without mpi4py. MpiComm: mpi4py.
Every call is collective: all ranks make the same calls in the same order."""
import os, numpy as np

def upload(xp, dst, src):
    """copy src (host or device) into the device slice dst. cupy.asarray of a pageable host array first copies all of it into a page-locked
    buffer of the same size, which the pinned pool keeps until free_all_blocks: the uploads of an exchange would leave a second host copy
    of the state (~16 B per entry) through the next pair step. ndarray.set copies from the host pointer itself (pinned or not); same bytes"""
    if isinstance(dst, np.ndarray) or not isinstance(src, np.ndarray): dst[...] = src       # by the arrays, not xp (the fake-MPI gate passes its own xp)
    else: dst.set(np.ascontiguousarray(src))

class ShmComm:
    def __init__(self, rank, size, barrier, tag):
        self.rank, self.size, self.tag, self.n = rank, size, tag, 0; self.barrier = self; self._b = barrier
        self.timeout = float(os.environ.get("SHM_TIMEOUT", "14400"))     # a dead rank must stop the others, not leave them waiting
        self.dir = f"{os.environ.get('SPARSE_SHM', '/dev/shm')}/ptsp_{tag}"; os.makedirs(self.dir, exist_ok=True)
    def wait(self):
        self._b.wait(self.timeout)
    def _fn(self, src, dst, part): return f"{self.dir}/{self.n}_{src}_{dst}_{part}.npy"
    def exchange(self, xp, arrs, off):
        """arrs = [key, amp] sorted by destination, host or device (the list is emptied, so the caller keeps no reference), off = P + 1 offsets
        (host). Each rank writes its two arrays once; each reader reads every rank's offsets, allocates its result once on the device and
        uploads its slices into it in order (own part, then the other ranks ascending), so the device holds the result and nothing more"""
        self.n += 1; n = int(off[-1]); r = self.rank; key, amp = arrs; arrs.clear(); dt = (np.int64, amp.dtype.char)
        for p, a in enumerate((key, amp)):
            mm = np.memmap(self._fn(r, 0, p), dtype=dt[p], mode="w+", shape=(max(n, 1),))
            if n: mm.__setitem__(slice(0, n), a) if isinstance(a, np.ndarray) else a.get(out=mm[:n])
            del mm
        np.save(self._fn(r, 1, 0), np.asarray(off, dtype=np.int64)); self.barrier.wait()
        o = {s: np.load(self._fn(s, 1, 0)) for s in range(self.size) if s != r}; part = [(r, int(off[r]), int(off[r + 1]))] + [(s, int(o[s][r]), int(o[s][r + 1])) for s in range(self.size) if s != r]
        tot = sum(j - i for _, i, j in part); K = xp.empty(tot, dtype=np.int64); A = xp.empty(tot, dtype=amp.dtype); w = 0
        for s, i, j in part:
            if j == i: continue
            for p, out in ((0, K), (1, A)):
                src = (key, amp)[p][i:j] if s == r else np.memmap(self._fn(s, 0, p), dtype=dt[p], mode="r", shape=(max(int(o[s][-1]), 1),))[i:j]
                upload(xp, out[w:w + j - i], src); del src
            w += j - i
        del key, amp; self.barrier.wait()
        for p in (0, 1): os.unlink(self._fn(r, 0, p))
        os.unlink(self._fn(r, 1, 0)); self.barrier.wait()
        return K, A
    def allreduce(self, a):
        self.n += 1
        np.save(self._fn(self.rank, 0, 0), a); self.barrier.wait()
        s = sum(np.load(self._fn(r, 0, 0)) for r in range(self.size)); self.barrier.wait()
        if self.rank == 0:
            for r in range(self.size): os.unlink(self._fn(r, 0, 0))
        self.barrier.wait(); return s
    def bcast(self, a, root=0):
        self.n += 1
        if self.rank == root: np.save(self._fn(root, 0, 1), a)
        self.barrier.wait(); b = np.load(self._fn(root, 0, 1)); self.barrier.wait()
        if self.rank == root: os.unlink(self._fn(root, 0, 1))
        self.barrier.wait(); return b

class MpiComm:
    def __init__(self):
        from mpi4py import MPI
        self.MPI, self.c = MPI, MPI.COMM_WORLD; self.rank, self.size = self.c.Get_rank(), self.c.Get_size()
    def exchange(self, xp, arrs, off):
        """pairwise Sendrecv in chunks: Alltoallv takes int counts and displacements, which a rank passes above 2^31 entries. As in ShmComm the
        list is emptied and the device arrays dropped before anything is uploaded, so the device holds one copy of the rank's share, and the
        received parts are joined in the same order (own part, then the other ranks ascending), so both backends hand the engine the same arrays"""
        r, P, CH, out = self.rank, self.size, 1 << 28, []
        host = [a if isinstance(a, np.ndarray) else a.get() for a in arrs]; arrs.clear()
        for a in host:
            got = {}
            for s in range(1, P):
                dst, src = (r + s) % P, (r - s) % P; x = a[off[dst]:off[dst + 1]]; n = self.c.sendrecv(x.size, dest=dst, source=src); y = np.empty(n, dtype=x.dtype); top = self.c.allreduce(max(x.size, n), op=self.MPI.MAX)      # the same number of calls on every rank of this shift
                for i in range(0, top + 1, CH): self.c.Sendrecv(x[i:i + CH], dst, 0, y[i:i + CH], src, 0)
                got[src] = y
            out.append(np.concatenate([a[off[r]:off[r + 1]]] + [got[q] for q in range(P) if q != r]))
        del host, got; res = []
        for o in out: d = xp.empty(o.size, dtype=o.dtype); upload(xp, d, o); res.append(d)
        return tuple(res)
    def exchange_parts(self, xp, part, cnt, drop):
        """the arrays of exchange, streamed: part(p) -> (key, amp) host arrays of the entries for rank p, cnt = P counts (host). One destination's
        part is on the host at a time next to what has been received, so the host holds about 1.1 times the rank's share instead of the 2.5
        times of exchange; drop() frees the device state after the last send, before the
        result is uploaded. Same order (own part, then the other ranks ascending) and the same collective calls on every rank"""
        r, P, CH = self.rank, self.size, 1 << 28; got = {r: part(r)}
        for s in range(1, P):
            dst, src = (r + s) % P, (r - s) % P; xs = part(dst) if cnt[dst] else None; ys = []
            for p in (0, 1):
                x = xs[p] if xs is not None else np.empty(0, dtype=got[r][p].dtype); n = self.c.sendrecv(x.size, dest=dst, source=src); y = np.empty(n, dtype=x.dtype); top = self.c.allreduce(max(x.size, n), op=self.MPI.MAX)
                for i in range(0, top + 1, CH): self.c.Sendrecv(x[i:i + CH], dst, 0, y[i:i + CH], src, 0)
                ys.append(y)
            got[src] = tuple(ys); del xs, ys; x = y = None       # x would hold the last sent part through the next part(dst)
        drop(); order = [r] + [q for q in range(P) if q != r]; tot = sum(got[q][0].size for q in order)
        K = xp.empty(tot, dtype=np.int64); A = xp.empty(tot, dtype=got[r][1].dtype); w = 0
        for q in order:
            k, a = got.pop(q); j = w + k.size
            if j > w: upload(xp, K[w:j], k); upload(xp, A[w:j], a)
            w = j; del k, a
        return K, A
    def allreduce(self, a):
        """the sum of ShmComm, in rank order from 0, gathered on rank 0 and broadcast: an MPI reduction adds in an order of its own, and on a
        degenerate rdm a change at 1e-16 picks another eigenbasis and so another truncation (in one 27-qubit case C4 moved by 5e-5)"""
        a = np.ascontiguousarray(a); buf = np.empty((self.size,) + a.shape, dtype=a.dtype) if self.rank == 0 else None; self.c.Gather(a, buf, root=0)
        s = np.empty_like(a)
        if self.rank == 0:
            t = 0
            for x in buf: t = t + x
            s[...] = t
        self.c.Bcast(s, root=0); return s
    def bcast(self, a, root=0):
        """a: on the other ranks an array of the same shape and dtype, overwritten"""
        a = np.ascontiguousarray(a).copy(); self.c.Bcast(a, root=root); return a
