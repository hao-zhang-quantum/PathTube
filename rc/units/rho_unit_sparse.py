#!/usr/bin/env python3
"""Sparse engine of co-moving qubit units: the algorithm of rho_unit_gpu.run_unit without the 2^n tensor, for 36 qubits and more. The state is two
arrays, key (one 64-bit integer per kept configuration: the unit labels packed side by side, label of unit u = (key >> sh[u]) & (d[u] - 1))
and amp. A unit label has the same bit order as in the dense engine (qubit U[u][j] = bit k - 1 - j of the label). Frames as in rho_unit.py.
Every operation on one unit or a pair of units is a dense matrix product on a block: sort by the labels of the other units, each distinct
value (a group) becomes one row of a g x d (or g x d_a x d_b) array, the block is multiplied by the frame, the entries are read back.
Differences from the dense engine, because the dense engine can hold the whole of 2^n between two cuts:
- gates of one moment on the same unit pair go through one change of frame (they act on different qubits, so they commute);
- only the two units of a pair move to a new eigenbasis (the reduced density matrix of any other unit is unchanged by the gates), and
  they go there straight from bare coordinates, without returning to the old frames, so a cut never sees the state in a stale frame;
- each pair step is followed by a cut to BUF * m (default 1), the end of a moment by the cut to m.
The result agrees with the dense engine exactly at m = 2^n and to a floor below.
Units come from unit_plan.plan: a plan may let a cross-unit gate give its SWAP away, which exchanges two qubits' positions in maps and moves no amplitude.
Several ranks (comm from sparse_comm): a group must not be split, so configurations are placed by a hash of the labels of units outside
the current pair (the shard units). Then a pair step needs no communication unless it touches a shard unit; the new shard units are the
ones used furthest ahead (as in cache replacement). Rank buffers hold 2 SLACK m / P (default SLACK 3); the cut to m is global, by a
histogram of |amp|^2 in steps of 1/64 octave, so the kept count is m to within one bin. A rank whose buffer filtered above the global
threshold lost entries of the global top m: LAST_STATS[...]["over"] counts such pair steps and must be 0 (raise SLACK otherwise).
SPARSE_BLOCK = entries per block (default 2^24); memory ~ SINK BUF m (class Sink, SINK default 2). Discarded weight in LAST_DISCARD, peak sizes in LAST_STATS.
Further environment variables: DTYPE c128 (default) | c64; GPU_EIGH = d, eigenproblems of dimension >= d on the GPU; SHARD_BITS (8), label bits beyond
log2 P that the shard units must provide; for the largest runs PT_STREAM = entries per chunk (the sorted state waits on the host during
pass 2) and PT_ASYNC = 1 (the driver's memory pool); diagnostics MEMPEAK = 1 | 2 (memory per stage), FRAME_DIAG = 1; ASLICE and
RDM_BLOCK, slice sizes.
usage: from rho_unit_sparse import run_unit; run_unit(xp, C, strings, m, shape, comm=None), xp = numpy or cupy; driver: rho_sparse_branch.py"""
import os, sys, time, numpy as np
from google_circ import PX, PY, PZ
from rho_google import program
from rho_unit import embed, apply_axes
from unit_plan import plan, SWAP

LAST_DISCARD = []                                                     # discarded weight per branch of the last run_unit call
LAST_STATS = []                                                       # per branch: dict(peak candidates, peak kept, block entries processed)

HBINS, HOFF = 150000, 148000                                          # histogram of the global cut: bins of 1/64 octave, down to |amp|^2 = 2^-2312
ASLICE = int(os.environ.get("ASLICE", str(1 << 26)))                                                     # entries per slice in adopt
RDM_BLOCK = int(float(os.environ.get("RDM_BLOCK", str(1 << 27))))                                        # entries per bucket of the final rdm (above it the state is split by a hash of the rest)
STREAM = int(float(os.environ.get("PT_STREAM", "0")))                 # > 0: pass 2 reads the sorted state from the host in chunks of about this many entries (whole blocks)
MEMPEAK, _HW = int(os.environ.get("MEMPEAK", "0")), [0, False]       # MEMPEAK=1: high-water of live device bytes per stage (State.lap), through an allocator hook
ASYNC, _POOL = int(os.environ.get("PT_ASYNC", "0")), [None]
def devpool(xp):
    """the device pool in use: cupy's default pool, or with PT_ASYNC = 1 the stream-ordered driver pool (cudaMallocAsync), set as the allocator on
    first use. After free_all_blocks the default pool can keep large blocks with 0 bytes in use, which at tens of 1e9 entries leaves the
    buffer of the Sink without room; the driver pool trims what is not in use"""
    if not ASYNC: return xp.get_default_memory_pool()
    if _POOL[0] is None: _POOL[0] = xp.cuda.MemoryAsyncPool(); xp.cuda.set_allocator(_POOL[0].malloc)
    return _POOL[0]
def mempeak_hook(xp):
    """the device allocator records max pool.used_bytes() after each malloc. The pool total at a stage end also counts the freed blocks it
    keeps, which cupy frees and retries on before it raises out-of-memory, so it bounds the need from above; the live high-water is the need"""
    if _HW[1] or xp is np: return
    pool = devpool(xp)
    def alloc(n): p = pool.malloc(n); _HW[0] = max(_HW[0], pool.used_bytes()); return p
    xp.cuda.set_allocator(alloc); _HW[1] = True
def host_hwm():
    """host high-water of this process (GiB, Linux VmHWM: page-locked parking included), 0 where /proc is absent; host_hwm_reset() starts
    the next stage's high-water from the current resident size (MEMPEAK)"""
    try:
        with open("/proc/self/status") as f:
            for l in f:
                if l.startswith("VmHWM:"): return int(l.split()[1]) / 2**20
    except OSError: pass
    return 0.0
def host_rss():
    """current resident size (GiB), with the anonymous / file / shmem split (Linux), for the MEMPEAK = 2 trace"""
    r = {}
    try:
        with open("/proc/self/status") as f:
            for l in f:
                if l.split(":")[0] in ("VmRSS", "RssAnon", "RssFile", "RssShmem"): r[l.split(":")[0]] = int(l.split()[1]) / 2**20
    except OSError: pass
    return r
def host_hwm_reset():
    try:
        with open("/proc/self/clear_refs", "w") as f: f.write("5")
    except OSError: pass
HASHK = 0x1E3779B97F4A7C15                                            # odd multiplier of the shard hash (wraps in int64)
def to_host(xp, a): return a.get() if xp is not np else a
def pinned_copy(xp, a):
    """host copy of a device array in page-locked memory (fast copies back in chunks); on numpy a plain copy, so the CPU gates run the same chunk logic"""
    if xp is np: return a.copy()
    mem = xp.cuda.PinnedMemory(max(1, a.nbytes))                     # exact size: the pool's alloc_pinned_memory rounds every request up to a power of two and pins
    h = np.frombuffer(xp.cuda.PinnedMemoryPointer(mem, 0), dtype=a.dtype, count=a.size); a.get(out=h); return h   # all of it, up to twice the memory needed (cupy 13.6)
def to_dev(xp, h):
    """device copy of a host array (on numpy the array itself). Through ndarray.set, not asarray: asarray from a pinned buffer puts the
    source on cupy's watch list, which keeps it (and so the whole parked buffer) alive past del and synchronize until a later pinned call"""
    if xp is np: return h
    d = xp.empty(h.shape, dtype=h.dtype); d.set(h); return d
def free_pinned(xp):
    """release the cached page-locked blocks: the parked copies are a large share of the host (16 B per entry in pass 2), and blocks of
    the last pair step's sizes would sit beside the next step's. The device is synchronized first: asarray from a pinned buffer is an
    asynchronous copy, its block stays in use until the copy is done, and free_all_blocks skips it, so without the synchronization the
    parked key and amp of groups() would stay on the host through pass 1, eigh and pass 2 (~16 B per entry)"""
    if xp is not np: xp.cuda.Device().synchronize(); xp.get_default_pinned_memory_pool().free_all_blocks()
def shard_dest(x, P):
    """rank of each configuration from its shard labels x (non-negative int64): multiply, fold, multiply, take the top bits, so every label
    bit reaches the result wherever the shard units sit in the key"""
    x = x ^ (x >> 17); x *= HASHK; x ^= (x >> 31) & 0x1ffffffff; x *= HASHK; x >>= 33; x &= 0x3fffffff; x *= P; x >>= 30; return x      # in place after the first step: one copy of x
def weight(a):
    """|a|^2 in the precision of a. In c64 entries below |a| ~ 1e-23 read as weight 0: their weight is below 1e-46, and the filter over a
    block costs more than all its matrix products when it goes through abs() and float64 (10-11 Tflop/s against 3e9 entries/s)"""
    return a.real * a.real + a.imag * a.imag
class State:
    """kept configurations: key (int64), amp (complex), and the unit packing"""
    def __init__(self, xp, U, ctype, comm=None):
        self.xp, self.comm, self.d, self.sh = xp, comm, [1 << len(g) for g in U], []; s = 0
        for g in U: self.sh.append(s); s += len(g)
        self.nbits = s
        if s > 62: raise ValueError(f"{s} qubits do not fit a 64-bit key")
        if ASYNC and xp is not np: devpool(xp)                         # the allocator before the first array of the run
        if MEMPEAK: mempeak_hook(xp); _HW[0] = 0; host_hwm_reset()   # a new run starts its first stage from zero
        n0 = 1 if comm is None or comm.rank == 0 else 0; self.key = xp.zeros(n0, dtype=xp.int64); self.amp = xp.ones(n0, dtype=ctype)
        self.disc = 0.0; self.ops = 0; self.peak = 0; self.moved = 0; self.shard = (); self.over = 0; self.efb = 0; self.lthr = 0.0; self.t = {}; self.mem = {}; self.live = {}; self.hlive = {}; self.diag = []; self.overlog = []; self.npair = 0; self.imb = 0.0; self.t0 = time.time()
    def lap(self, name):
        """wall time per stage, and the device pool at its end (GB, largest over the run), for the profile in LAST_STATS. The cached blocks
        are freed here, so each stage starts from its live arrays: the value bounds that stage's peak from above, and a buffer of a new size
        does not sit beside blocks of the last stage that no request fits"""
        now = time.time(); self.t[name] = self.t.get(name, 0.0) + now - self.t0; self.t0 = now; du = dt = 0.0
        if self.xp is not np:
            pool = devpool(self.xp); self.mem[name] = max(self.mem.get(name, 0.0), pool.total_bytes() / 2**30); pool.free_all_blocks()
            if MEMPEAK: self.live[name] = max(self.live.get(name, 0.0), _HW[0] / 2**30); _HW[0] = pool.used_bytes()
            du, dt = pool.used_bytes() / 2**30, pool.total_bytes() / 2**30   # after free_all_blocks: total - used is held by chunks with a live block in them
        if MEMPEAK:
            hw = host_hwm(); self.hlive[name] = max(self.hlive.get(name, 0.0), hw)
            if MEMPEAK >= 2 and (self.comm is None or self.comm.rank == 0):   # one line per stage end: pair step, stage, entries, host high-water and resident split, device pool
                r = host_rss(); n = -1 if self.key is None else int(self.key.size)
                print(f"@@HT {self.npair} {name} n {n} hwm {hw:.2f} rss {r.get('VmRSS', 0):.2f} anon {r.get('RssAnon', 0):.2f} file {r.get('RssFile', 0):.2f} shm {r.get('RssShmem', 0):.2f} dev_used {du:.2f} dev_total {dt:.2f}", file=sys.stderr, flush=True)
            host_hwm_reset()
    def label(self, key, u): return (key >> self.sh[u]) & (self.d[u] - 1)
    def mask(self, *us):
        m = 0
        for u in us: m |= (self.d[u] - 1) << self.sh[u]
        return m
    def groups(self, *us, gi=True, packed=False):
        """order, group index of every sorted entry (None for gi = False), keys of the groups (labels of us cleared), first entry of every group
        (host, one extra at the end; uint32 while n < 2^32). packed = True: the group keys stay in the 32-bit packing of rest32 when it applies,
        self.rsegs = its segments (unpack(keys, self.rsegs) gives the int64 keys), else self.rsegs = None"""
        xp = self.xp; R = self.rest32(us) if STREAM else None; n = int(self.key.size); self.rsegs = None
        if R is None: rest = self.key & ~self.mask(*us)
        else:                                                         # PT_STREAM: the sort sees the rest packed in 32 bits, key and amp wait on the host
            rest, segs = R; hk, ha = pinned_copy(xp, self.key), pinned_copy(xp, self.amp); self.key = self.amp = None
            if xp is not np: devpool(xp).free_all_blocks()
        o = xp.argsort(rest)
        if n == 0:
            if R is not None: self.key, self.amp = to_dev(xp, hk), to_dev(xp, ha)
            return o, xp.zeros(0, dtype=xp.int64), xp.zeros(0, dtype=xp.int64), np.zeros(1, dtype=np.int64)
        st, rk, prev = [], [], None                                   # the sorted labels slice by slice (ASLICE): never the whole sorted copy beside rest and o
        for i in range(0, n, ASLICE):
            r = rest[o[i:i + ASLICE]]; s = xp.empty(r.size, dtype=bool); s[1:] = r[1:] != r[:-1]
            if prev is None: s[:1] = True
            else: s[:1] = r[:1] != prev
            prev = r[-1:].copy(); st.append(s); rk.append(r[s]); del r
        del rest; start = st[0] if len(st) == 1 else xp.concatenate(st); st.clear(); rkeys = rk[0] if len(rk) == 1 else xp.concatenate(rk); rk.clear()
        if R is not None:
            if packed: self.rsegs = segs
            else: rkeys = self.unpack(rkeys, segs)
            self.key = to_dev(xp, hk); del hk; self.amp = to_dev(xp, ha); del ha; free_pinned(xp)
        f = xp.flatnonzero(start); odt = np.uint32 if n < 2**32 else np.int64    # groups are mostly single entries (ng ~ n), so off costs ~8 B per entry
        off = np.empty(int(f.size) + 1, dtype=odt); off[:-1] = to_host(xp, f.astype(odt)); off[-1] = n; del f   # on the host through the pair step in int64
        return o, (xp.cumsum(start) - 1 if gi else None), rkeys, off
    def rest32(self, us):
        """the labels of every unit but us packed into uint32, slice by slice, with the bit fields of us removed: the packing keeps the order
        of key & ~mask(us), so the groups and their order are those of the int64 sort (an argsort of 4-byte keys and their sort buffers take
        about half the memory). (packed, segments) or None if more than 32 bits remain"""
        xp = self.xp; fs = sorted((self.sh[u], self.sh[u] + int(np.log2(self.d[u]))) for u in us); segs, lo, pos = [], 0, 0
        for a, b in fs + [(self.nbits, self.nbits)]:
            if a > lo: segs.append((lo, a - lo, pos)); pos += a - lo
            lo = b
        if pos > 32: return None
        n = int(self.key.size); out = xp.empty(n, dtype=xp.uint32)
        for i in range(0, n, ASLICE):
            k = self.key[i:i + ASLICE]; r = xp.zeros(k.size, dtype=xp.int64)
            for s0, w, p in segs: r |= ((k >> s0) & ((1 << w) - 1)) << p
            out[i:i + ASLICE] = r.astype(xp.uint32); del k, r
        return out, segs
    def unpack(self, r, segs):
        """int64 keys with the labels of us cleared, from packed rests (the inverse of rest32)"""
        xp = self.xp; r = r.astype(xp.int64); k = xp.zeros(r.size, dtype=xp.int64)
        for s0, w, p in segs: k |= ((r >> p) & ((1 << w) - 1)) << s0
        return k
    def threshold(self, a2_of, n, m):
        """the m-th largest of n weights given slice by slice (a2_of(i) = weights i .. i + ASLICE), 0 if n <= m: a histogram finds the bin of
        the m-th largest, only that bin is partitioned"""
        xp = self.xp; thr = 0.0
        def bins(a): nz = a > 0; return (xp.floor(xp.log2(xp.where(nz, a, xp.ones_like(a))) * 64).astype(xp.int64) + HOFF) * nz
        if n > m:
            h = np.zeros(HBINS, dtype=np.int64)
            for i in range(0, n, ASLICE): h += to_host(xp, xp.bincount(bins(a2_of(i)), minlength=HBINS)[:HBINS]).astype(np.int64)
            h[0] = 0; c = np.cumsum(h[::-1])[::-1]
            if c[1] > m:
                eb = int(np.nonzero(c >= m)[0].max()); need = m - (int(c[eb + 1]) if eb + 1 < HBINS else 0)
                vals = xp.concatenate([(lambda a: a[bins(a) == eb])(a2_of(i)) for i in range(0, n, ASLICE)]); thr = float(xp.partition(vals, vals.size - need)[vals.size - need])
        return thr
    def compact(self, K, A, n, m):
        """adopt for the buffer of a Sink, in place: the kept entries of K[:n], A[:n] move to the front in their order, slice by slice (the
        kept entries of a slice are copied out before they land at or before its start, so no unread entry is overwritten). Same slices as
        adopt on the joined arrays, so the same entries, order and S.disc, digit by digit. Returns the kept count and the threshold"""
        xp = self.xp; self.peak = max(self.peak, n); thr = self.threshold(lambda i: weight(A[i:min(n, i + ASLICE)]), n, m); w = 0
        for i in range(0, n, ASLICE):
            j = min(n, i + ASLICE); a = weight(A[i:j]); keep = (a >= thr) & (a > 0); self.disc += float(xp.sum(a, dtype=xp.float64) - xp.sum(a[keep], dtype=xp.float64))
            k = K[i:j][keep]; c = int(k.size); A[w:w + c] = A[i:j][keep]; K[w:w + c] = k; w += c; del k, a, keep
        return w, thr
    def adopt(self, keys, amps, m):
        """the kept entries of a sweep over blocks: drop zeros, keep the m largest |amp|^2 (ties kept, as np.partition in rho_table.topm_set).
        Slice by slice, as cut() in rho_unit_gpu, so the peak is the candidates plus the kept entries"""
        xp = self.xp; key = keys[0] if len(keys) == 1 else xp.concatenate(keys); keys.clear()     # the keys go before the amplitudes are joined, or the peak is twice the buffer
        amp = amps[0] if len(amps) == 1 else xp.concatenate(amps); amps.clear()
        self.key = self.amp = None; n = int(key.size); self.peak = max(self.peak, n); dt = amp.dtype     # a slice of the old arrays would keep them allocated
        a2_of = lambda i: weight(amp[i:i + ASLICE]); thr = self.threshold(a2_of, n, m)
        K, A = [], []
        for i in range(0, n, ASLICE):
            a = a2_of(i); keep = (a >= thr) & (a > 0); self.disc += float(xp.sum(a, dtype=xp.float64) - xp.sum(a[keep], dtype=xp.float64)); K.append(key[i:i + ASLICE][keep]); A.append(amp[i:i + ASLICE][keep])
        del key, amp; self.key, self.amp = (xp.concatenate(K), xp.concatenate(A)) if K else (xp.zeros(0, dtype=xp.int64), xp.zeros(0, dtype=dt)); return thr
    def cut(self, m):
        """global cut to m (ties of the bin kept): a histogram over slices, summed over the ranks, gives the bin of the m-th largest; the
        entries at or above it, nonzero, move to the front in place (as State.compact), then are copied out one array at a time, so the
        peak is the state plus one slice. The kept entries and their order are those of a cut on the whole arrays; S.disc is summed by
        slices, so it differs in its last digits. Returns the threshold, 0 if nothing above the zeros was cut"""
        if self.comm is None:
            if self.key.size > m: self.adopt([self.key], [self.amp], m)
            return 0.0
        xp = self.xp; n = int(self.key.size); K, A = self.key, self.amp; self.key = self.amp = None
        def bins(a): nz = a > 0; return (xp.floor(xp.log2(xp.where(nz, a, xp.ones_like(a))) * 64).astype(xp.int32) + HOFF) * nz
        h = np.zeros(HBINS, dtype=np.int64)
        for i in range(0, n, ASLICE): h += to_host(xp, xp.bincount(bins(weight(A[i:i + ASLICE])), minlength=HBINS)[:HBINS]).astype(np.int64)
        h[0] = 0; h = self.comm.allreduce(h); c = np.cumsum(h[::-1])[::-1]; cutting = c[0] > m
        eb = int(np.nonzero(c >= m)[0].max()) if cutting else 0; w = 0
        for i in range(0, n, ASLICE):
            j = min(n, i + ASLICE); a = weight(A[i:j]); keep = (bins(a) >= eb) & (a > 0)
            if cutting: self.disc += float(xp.sum(a, dtype=xp.float64) - xp.sum(a[keep], dtype=xp.float64))
            k = K[i:j][keep]; q = int(k.size); A[w:w + q] = A[i:j][keep]; K[w:w + q] = k; w += q; del k, a, keep
        k = K[:w].copy(); del K; self.key = k; k = A[:w].copy(); del A; self.amp = k
        return 2.0 ** ((eb - HOFF) / 64) if cutting else 0.0
    def reshard(self, units):
        """place every configuration by a hash of the labels of units. The entries for each rank are gathered in their order (a stable
        partition by destination) straight into host arrays, which both backends send from, so the device holds the state and one rank's part"""
        xp, P = self.xp, self.comm.size; self.shard = tuple(units); n = int(self.key.size)
        dest = xp.empty(n, dtype=xp.int32); msk = self.mask(*units)       # the hash slice by slice (ASLICE): each of its steps makes a temporary of its input
        for i in range(0, n, ASLICE): dest[i:i + ASLICE] = shard_dest(self.key[i:i + ASLICE] & msk, P)   # (on the whole state they would set the memory peak of the split)
        cnt = to_host(xp, xp.bincount(dest, minlength=P)[:P]).astype(np.int64) if n else np.zeros(P, dtype=np.int64)
        off = np.r_[0, np.cumsum(cnt)]; self.moved += int(off[-1] - cnt[self.comm.rank])
        if hasattr(self.comm, "exchange_parts"):        # MpiComm: one destination's part on the host at a time (the split is inside the exchange)
            def part(p): idx = xp.flatnonzero(dest == p); return to_host(xp, self.key[idx]), to_host(xp, self.amp[idx])
            def drop(): nonlocal dest; dest = None; self.key = self.amp = None
            self.lap("split"); self.key, self.amp = self.comm.exchange_parts(xp, part, cnt, drop); free_pinned(xp); self.lap("exchange"); return
        hk = np.empty(n, dtype=np.int64); ha = np.empty(n, dtype=self.amp.dtype)
        for p in range(P):
            if cnt[p]: idx = xp.flatnonzero(dest == p); hk[off[p]:off[p + 1]] = to_host(xp, self.key[idx]); ha[off[p]:off[p + 1]] = to_host(xp, self.amp[idx]); del idx
        del dest; self.key = self.amp = None; self.lap("split")
        self.key, self.amp = self.comm.exchange(xp, [hk, ha], off); free_pinned(xp); self.lap("exchange")   # no staging copy is left (sparse_comm.upload); a guard
class Sink:
    """running top-m of a sweep over blocks: when the buffer passes SINK m (default 2) it is cut to m and the threshold rises, so later
    blocks are filtered as they come. An entry outside the top m of a subset is outside the top m of the whole, so the kept entries and
    their order do not depend on SINK; S.disc does, in its last digits (the sum is split at other places). One preallocated buffer
    (key, amp) of SINK m + one block, written at an offset and compacted in place (State.compact): memory 16 SINK m bytes in c64, no copy
    when it is cut and no pieces of every size left in the pool. Weight filtered here goes to S.disc. The start threshold changes the
    result only if the threshold falls by more than 8 in one step; then fewer than m entries survive, which pair_step counts in S.over."""
    def __init__(self, S, m, block, total, dtype):
        """block: most entries one add can bring; total: all candidates of the sweep (an early layer far below m allocates only those)"""
        self.S, self.m, self.thr, self.n = S, m, S.lthr / 8, 0; self.thr0 = self.thr; self.lost = False      # start from the last cut's threshold / 8; lost: nonzero weight left the buffer
        self.lim = int(float(os.environ.get("SINK", "2")) * m); c = min(self.lim + block, total) + 1; self.K = S.xp.empty(c, dtype=S.xp.int64); self.A = S.xp.empty(c, dtype=dtype)
    def add(self, rkeys, X, shifts):
        """X (g, d_1, ...): entry (r, x_1, ...) is the configuration rkeys[r] | x_1 << shifts[0] | ..."""
        S, xp = self.S, self.S.xp; a2 = weight(X); hit = a2 >= self.thr if self.thr > 0 else a2 > 0
        if self.thr > 0: dw = float(xp.sum(a2, dtype=xp.float64) - xp.sum(a2[hit], dtype=xp.float64)); S.disc += dw; self.lost |= dw > 0
        idx = xp.nonzero(hit); del a2, hit; key = rkeys[idx[0]]; c = int(key.size)
        for i, sh in zip(idx[1:], shifts): key = key | (i.astype(xp.int64) << sh)
        if self.n + c > self.K.size:                                  # ties kept above m: grow by half (not seen, the buffer has one block of room)
            g = max(self.n + c, self.K.size * 3 // 2); K = xp.empty(g, dtype=self.K.dtype); K[:self.n] = self.K[:self.n]; self.K = K
            A = xp.empty(g, dtype=self.A.dtype); A[:self.n] = self.A[:self.n]; self.A = A; del K, A
        self.K[self.n:self.n + c] = key; self.A[self.n:self.n + c] = X[idx]; self.n += c; del key, idx
        if self.n > self.lim: self.n, t = S.compact(self.K, self.A, self.n, self.m); self.thr = max(self.thr, t); self.lost |= t > 0
    def done(self):
        """the kept entries into S.key, S.amp (exact-size copies, the buffer is released)"""
        S = self.S; self.n, t = S.compact(self.K, self.A, self.n, self.m); self.thr = max(self.thr, t); self.lost |= t > 0
        if STREAM:                                                    # the kept keys wait on the host: the amplitude copy goes into the freed key buffer, the keys into the
            xp = S.xp; hk = pinned_copy(xp, self.K[:self.n]); self.K = None   # freed amplitude buffer, so the card never holds the buffer and a copy beside it
            S.amp = self.A[:self.n].copy(); self.A = None                 # (K[:n].copy() beside the buffer runs out of device memory at the largest m)
            if xp is np: S.key = hk
            else: S.key = xp.empty(hk.size, dtype=xp.int64); S.key.set(hk); del hk; free_pinned(xp)
            return
        S.key = self.K[:self.n].copy(); self.K = None; S.amp = self.A[:self.n].copy(); self.A = None      # one buffer at a time: the freed keys serve the amplitude copy

def eig_desc(xp, rho, dev, S):
    """eigenvectors of a unit rdm (host complex128), descending. dev (GPU_EIGH = d, units of dimension >= d): cusolver on this rank's device, kept
    only if finite and orthonormal (max |W^H W x - x| < 1e-8 max |x| for 4 random x: O(d^2) memory, no d x d check matrix), else redone on the host,
    counted in S.efb (cusolver can return non-finite or non-orthonormal vectors on rank-deficient rdms). On the host
    a 2^12 rdm takes ~20 s, a 2^14 one ~20 min"""
    if dev:
        W = xp.linalg.eigh(xp.asarray(rho))[1][:, ::-1]; x = xp.asarray(np.random.default_rng(len(rho)).standard_normal((len(rho), 4)))
        ok = bool(xp.isfinite(W).all()) and float(xp.abs(W.conj().T @ (W @ x) - x).max() / xp.abs(x).max()) < 1e-8   # largest entry: a 2-norm would dilute one bad column by sqrt(d)
        W = to_host(xp, W) if ok else None; devpool(xp).free_all_blocks()
        if ok: return np.ascontiguousarray(W)
        S.efb += 1
    return np.linalg.eigh(rho)[1][:, ::-1].copy()

def blocks(ng, per_group, cap):
    g = max(1, cap // per_group)
    for a in range(0, ng, g): yield a, min(ng, a + g)

def pair_step(S, ua, ub, gates, Fa, Fb, m, gm, cap):
    """the gates (G, ja, jb) between units ua, ub, two passes over the blocks. Pass 1, in bare coordinates of the two units after the gates:
    the two reduced density matrices. Pass 2: the same blocks projected on their eigenvectors (descending), which are the new frames, so
    the cut to m sees the state in the basis where it is compact. Returns the new frames."""
    xp = S.xp; o, _, rkeys, off = S.groups(ua, ub, gi=False, packed=bool(STREAM)); segs = S.rsegs; n = int(o.size)   # streamed: the group keys parked in 4 B
    la, lb = xp.empty(n, dtype=xp.int32), xp.empty(n, dtype=xp.int32)   # labels of the sorted entries slice by slice (ASLICE): no sorted key copy, no
    for i in range(0, n, ASLICE):                                     # int64 temporaries of the whole state (they would set the peak of this stage)
        k = S.key[o[i:i + ASLICE]]; la[i:i + ASLICE] = S.label(k, ua); lb[i:i + ASLICE] = S.label(k, ub); del k
    S.key = xp.zeros(0, dtype=xp.int64); amp = xp.empty(n, dtype=S.amp.dtype)    # nothing reads the old arrays again (a [:0] view would keep them allocated)
    for i in range(0, n, ASLICE): amp[i:i + ASLICE] = S.amp[o[i:i + ASLICE]]
    del o; S.amp = xp.zeros(0, dtype=amp.dtype)                       # the old amplitudes go as soon as their sorted copy is made
    if xp is not np: devpool(xp).free_all_blocks()
    S.lap("group")
    da, db = S.d[ua], S.d[ub]; ka, kb = int(np.log2(da)), int(np.log2(db)); Fa_, Fb_ = xp.asarray(Fa, dtype=amp.dtype), xp.asarray(Fb, dtype=amp.dtype)
    Gs = [(xp.asarray(G, dtype=amp.dtype), ja, jb) for G, ja, jb in gates]; ng = int(rkeys.size)
    def bare(a, b, base=(0, 0)):
        """group index of each entry within the block from the group starts (host), so no index array of the whole state is held. a, b are
        global group indices; la, lb, amp hold the entries from entry base[1] on (a chunk of the sorted state in the streamed pass 2)"""
        i, j = int(off[a]), int(off[b]); g = b - a; z = xp.zeros(j - i, dtype=xp.int32); z[xp.asarray(off[a + 1:b] - i)] = 1; s = base[1]
        X = xp.zeros((g, da, db), dtype=amp.dtype); X[xp.cumsum(z, dtype=xp.int32), la[i - s:j - s], lb[i - s:j - s]] = amp[i - s:j - s]; del z
        X = (Fa_ @ X) @ Fb_.T
        for G, ja, jb in Gs:                                          # axes of X.reshape(g, 2, ..., 2): 1 + ja on unit a, 1 + ka + jb on unit b
            sh = X.shape; Y = xp.moveaxis(X.reshape([g] + [2] * (ka + kb)), [1 + ja, 1 + ka + jb], [0, 1]); s2 = Y.shape
            X = xp.moveaxis((G @ Y.reshape(4, -1)).reshape(s2), [0, 1], [1 + ja, 1 + ka + jb]).reshape(sh)
        S.ops += g * da * db * (da + db) + 4 * len(Gs) * g * da * db; return X
    ra, rb = xp.zeros((da, da), dtype=xp.complex128), xp.zeros((db, db), dtype=xp.complex128)
    for a, b in blocks(ng, da * db, cap):
        X = bare(a, b); ra += xp.tensordot(X, X.conj(), axes=([0, 2], [0, 2])).astype(xp.complex128); rb += xp.tensordot(X, X.conj(), axes=([0, 1], [0, 1])).astype(xp.complex128)
        S.ops += (b - a) * da * db * (da + db); del X
    S.lap("pass1"); ra, rb = to_host(xp, ra), to_host(xp, rb)
    if S.comm is not None: ra, rb = S.comm.allreduce(ra), S.comm.allreduce(rb)
    r, P = (0, 1) if S.comm is None else (S.comm.rank, S.comm.size); g = int(os.environ.get("GPU_EIGH", "0")); ga, gb = (g and xp is not np and d >= g for d in (da, db))
    roota, rootb = 0, (1 % P if gb else 0)                           # on the host both on rank 0, as when every rank solved and rank 0's result went out
    Wa = eig_desc(xp, ra, ga, S) if r == roota else np.empty((da, da), dtype=complex); Wb = eig_desc(xp, rb, gb, S) if r == rootb else np.empty((db, db), dtype=complex)
    if S.comm is not None: Wa, Wb = S.comm.bcast(Wa, roota), S.comm.bcast(Wb, rootb)   # one result for all ranks, whatever LAPACK does with degeneracies
    tot = ng * da * db if S.comm is None else int(S.comm.allreduce(np.array([ng * da * db], dtype=np.int64))[0])
    if tot <= gm: S.lthr = 0.0                                        # no cut can follow (early layers): a start threshold would only drop entries the top gm keeps
    S.lap("eigh"); Pa, Pb = xp.asarray(Wa.conj().T, dtype=amp.dtype), xp.asarray(Wb.conj(), dtype=amp.dtype)
    if STREAM:                                                        # the sorted input waits on the host while the Sink buffer is on the device
        if max(da, db) > 1 << 16: raise ValueError("PT_STREAM packs both unit labels in 32 bits: units of at most 16 qubits")
        lab = xp.empty(n, dtype=xp.uint32)                            # both labels in one uint32, slice by slice (no whole-state temporaries, 4 B per entry less on the host)
        for i in range(0, n, ASLICE): lab[i:i + ASLICE] = (la[i:i + ASLICE].astype(xp.uint32) << 16) | lb[i:i + ASLICE].astype(xp.uint32)
        del la, lb
        hlab, hamp, hrk = (pinned_copy(xp, x) for x in (lab, amp, rkeys)); del lab, amp, rkeys
        S.lap("park")                                                 # frees the pool (as before) and, under MEMPEAK = 2, prints what the pool still holds before the Sink buffer
    out = Sink(S, m, max(cap, da * db), ng * da * db, hamp.dtype if STREAM else amp.dtype)
    if STREAM:
        g = max(1, cap // (da * db)); step = g * max(1, STREAM // cap)  # whole blocks per chunk, so the blocks and their order are those of the resident path
        for c0 in range(0, ng, step):
            c1 = min(ng, c0 + step); i0, i1 = int(off[c0]), int(off[c1])
            lab = to_dev(xp, hlab[i0:i1]); la, lb = (lab >> 16).astype(xp.int32), (lab & 0xFFFF).astype(xp.int32); del lab
            amp = to_dev(xp, hamp[i0:i1]); rk = to_dev(xp, hrk[c0:c1]); base = (c0, i0)
            if segs is not None: rk = S.unpack(rk, segs)
            for a, b in blocks(c1 - c0, da * db, cap):
                X = (Pa @ bare(c0 + a, c0 + b, base)) @ Pb; S.ops += (b - a) * da * db * (da + db)
                out.add(rk[a:b], X, (S.sh[ua], S.sh[ub])); del X
            del la, lb, amp, rk
        del hlab, hamp, hrk; free_pinned(xp); S.lap("pass2"); out.done(); S.lap("sink"); thr = S.cut(gm); S.lap("cut")
    else:
        for a, b in blocks(ng, da * db, cap):
            X = (Pa @ bare(a, b)) @ Pb; S.ops += (b - a) * da * db * (da + db)
            out.add(rkeys[a:b], X, (S.sh[ua], S.sh[ub])); del X
        S.lap("pass2"); del la, lb, amp, rkeys; out.done(); S.lap("sink"); thr = S.cut(gm); S.lap("cut")   # the sorted state goes before the cut
    if S.comm is None: thr = out.thr if int(S.key.size) >= gm else 0.0
    if (out.thr > thr > 0) or (out.lost and thr == 0):               # the buffer filtered above the final threshold, or dropped weight on a step with no cut: entries of the global top m were lost
        S.over += 1; S.overlog.append((S.npair, ua, ub, "rank" if thr > 0 else "nocut", int(S.key.size), m, out.thr, thr))   # this rank's kept count against its buffer m
    S.npair += 1
    S.lthr = thr
    if S.comm is not None: S.imb = max(S.imb, int(S.key.size) * S.comm.size / max(1, gm))   # this rank's kept count after the cut against m / P: SLACK must stay above it
    if int(os.environ.get("FRAME_DIAG", "0")): frame_diag(S, ua, ub)
    return Wa, Wb

def frame_diag(S, ua, ub):
    """FRAME_DIAG = 1 (off by default, reads only): how many labels of the two new frames the kept state uses. Per unit, the kept weight by
    label (labels are eigenvectors in descending order), summed over the ranks; r(q) = fewest leading labels holding a fraction q of it.
    If r(0.99) is far below d, the pair steps rotate d x d blocks whose last d - r columns carry almost nothing (S.diag rows)"""
    xp = S.xp; a2 = weight(S.amp).astype(xp.float64)
    for u in (ua, ub):
        h = to_host(xp, xp.bincount(S.label(S.key, u), weights=a2, minlength=S.d[u])[:S.d[u]]) if a2.size else np.zeros(S.d[u])
        if S.comm is not None: h = S.comm.allreduce(h)
        c = np.cumsum(h) / max(h.sum(), 1e-300); S.diag.append((len(S.diag) // 2, u, S.d[u]) + tuple(int(np.searchsorted(c, q) + 1) for q in (0.9, 0.99, 0.999)))

def rdm_part(S, u, cap):
    xp = S.xp; o, gi, rkeys, off = S.groups(u); lab = S.label(S.key[o], u); amp = S.amp[o]; d = S.d[u]; rho = xp.zeros((d, d), dtype=xp.complex128); ng = int(rkeys.size)
    for a, b in blocks(ng, d, cap):
        i, j = int(off[a]), int(off[b]); X = xp.zeros((b - a, d), dtype=amp.dtype); X[gi[i:j] - a, lab[i:j]] = amp[i:j]
        rho += (X.T @ X.conj()).astype(xp.complex128)
    return to_host(xp, rho)
def rdm(S, u, cap):
    """reduced density matrix of unit u. Above RDM_BLOCK entries the entries go into buckets by a hash of their rest (the labels of every
    unit but u), so each group lies in one bucket, and each bucket is sorted on its own: at 40 qubits and m of tens of 1e9 one argsort of
    the whole state (int64 rest, more than 32 bits, so no packing) does not fit in device memory"""
    xp = S.xp; n = int(S.key.size); nb = max(1, -(-n // RDM_BLOCK))
    if nb == 1: rho = rdm_part(S, u, cap)
    else:
        K, A = S.key, S.amp; nm = ~S.mask(u); bk = xp.empty(n, dtype=xp.int32); rho = 0
        for i in range(0, n, ASLICE): bk[i:i + ASLICE] = shard_dest(K[i:i + ASLICE] & nm, nb)
        if xp is not np: devpool(xp).free_all_blocks()
        for h in range(nb):
            idx = xp.flatnonzero(bk == h); S.key, S.amp = K[idx], A[idx]; del idx
            rho = rho + rdm_part(S, u, cap); S.key = S.amp = None
        S.key, S.amp = K, A; del bk
    return rho if S.comm is None else S.comm.allreduce(rho)

def pair_sequence(C, ops, maps):
    seq = []
    for op in ops:
        if op[0] != "m": continue
        p = []; uof = maps[op[1]]
        for g in C["moments"][op[1]]:
            if g[0] == "2q" and uof[g[2]][0] != uof[g[3]][0]:
                e = tuple(sorted((uof[g[2]][0], uof[g[3]][0])))
                if e not in p: p.append(e)
        seq.extend(sorted(p))
    return seq
def next_shard(seq, i, nu, need, bits):
    """units for the shard before pair seq[i]: outside that pair, the ones next used furthest ahead, until the labels give 2^need values;
    fewer (down to need - SHARD_BITS) are allowed, and run_unit then gives that pair step the global buffer"""
    def nxt(u):
        for j in range(i + 1, len(seq)):
            if u in seq[j]: return j
        return len(seq)
    pick, have = [], 0
    for u in sorted((u for u in range(nu) if u not in seq[i]), key=lambda u: (-nxt(u), -bits[u])):
        pick.append(u); have += bits[u]
        if have >= need: break
    if have < need - int(os.environ.get("SHARD_BITS", "8")): raise ValueError(f"units outside pair {seq[i]} give {have} label bits: too few for this many ranks")
    return pick
def run_unit(xp, C, strings, m, shape, comm=None):
    n, qm = C["n"], C["qm"]; N = 1 << n; ops = program(C); U, maps, sw = plan(C, shape); out = []; k = [len(g) for g in U]
    cap = int(os.environ.get("SPARSE_BLOCK", str(1 << 24))); mb = m if m >= N else min(N, int(m * float(os.environ.get("BUF", "1"))))
    ctype = {"c128": xp.complex128, "c64": xp.complex64}[os.environ.get("DTYPE", "c128")]
    LAST_DISCARD.clear(); LAST_STATS.clear(); P = 1 if comm is None else comm.size
    ml = mb if P == 1 else min(N, int(mb * float(os.environ.get("SLACK", "3")) / P)); seq = pair_sequence(C, ops, maps); need = int(np.ceil(np.log2(P))) + int(os.environ.get("SHARD_BITS", "8"))
    def fmul(G, pos, Fu, kk): return apply_axes(Fu.reshape([2] * kk + [Fu.shape[1]]), G, list(pos)).reshape(Fu.shape)
    for st in strings:
        S = State(xp, U, ctype, comm); ipair = 0; F = [np.eye(1 << len(g), dtype=complex) for g in U]; uof = maps[0]
        def frame1(G, q):
            u, j = uof[q]; F[u] = fmul(G, [j], F[u], k[u])
        for op in ops:
            if op[0] == "m":
                uof = maps[op[1]]; gates = list(enumerate(C["moments"][op[1]])); pairs = {}
                for gi, g in (reversed(gates) if op[2] else gates):
                    G = SWAP @ g[1] if gi in sw[op[1]] else g[1]; G = G.conj().T if op[2] else G
                    if g[0] == "1q": frame1(G, g[2]); continue
                    (ua, ja), (ub, jb) = uof[g[2]], uof[g[3]]
                    if ua == ub: F[ua] = fmul(G, [ja, jb], F[ua], k[ua]); continue
                    if ua > ub: ua, ja, ub, jb = ub, jb, ua, ja; G = G.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                    pairs.setdefault((ua, ub), []).append((G, ja, jb))
                for (ua, ub), gl in sorted(pairs.items(), key=lambda t: t[0]):     # same order as pair_sequence, forward or reversed
                    if P > 1:
                        if not S.shard or ua in S.shard or ub in S.shard: S.reshard(next_shard(seq, ipair, len(U), need, k))
                    assert seq[ipair] == (ua, ub); ipair += 1; coarse = P > 1 and sum(k[u] for u in S.shard) < need      # few shard labels: a rank may hold far more than m / P of the top m
                    F[ua], F[ub] = pair_step(S, ua, ub, gl, F[ua], F[ub], mb if coarse else ml, mb, cap)
                if pairs: S.cut(m); S.lap("mcut")
                uof = maps[op[1]] if op[2] else maps[op[1] + 1]
            elif op[0] == "P":
                if st is not None:
                    for q, p in enumerate(st[op[1]]):
                        if p: frame1((PX, PY, PZ)[p - 1], q)
            elif op[0] == "X":
                for q in C["bf"]: frame1(PX, q)
            else: frame1(PZ, qm)
        u, j = uof[qm]
        if P > 1 and u in S.shard: S.reshard([x for x in range(len(U)) if x != u])
        Mf = F[u].conj().T @ embed(PZ, [j], k[u]) @ F[u]; rho = rdm(S, u, cap); out.append(float(np.trace(Mf @ rho).real))
        if P > 1: S.disc = float(comm.allreduce(np.array([S.disc]))[0])
        kept = float(np.trace(rho).real)                              # every step is unitary or a cut: kept + discarded weight = 1
        if abs(kept + S.disc - 1) > 1e-3: raise FloatingPointError(f"norm not conserved: kept {kept:.6g} + discarded {S.disc:.6g} != 1")
        LAST_DISCARD.append(S.disc); LAST_STATS.append(dict(peak=S.peak, kept=int(S.key.size), ops=S.ops, moved=S.moved, over=S.over, overlog=S.overlog, efb=S.efb, t=S.t, mem=S.mem, live=S.live, hlive=S.hlive, diag=S.diag, imb=S.imb))
    return out
