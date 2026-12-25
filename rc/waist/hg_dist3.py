#!/usr/bin/env python3
"""Hourglass (waist) engine on several GPUs with everything large on disk. Edit only hg_dist3.py: the production engine
hgt_dist.py (the same engine with the generalized cut of hgt.py) is generated from it by mk_hgt.py (gate M1).
Same chain, estimator, thresholds and random draws as hg_dist.py (one generator per (replica, stage, block)), with three changes:
  (1) resume: every stage leaves a complete record on disk and a rerun in the same work directory continues from the
      last finished step. Stage 2 checkpoints each c-slice (sample files are cut back to the last finished slice), stage 3 each replica
      per rank, the cross step per rank. Barrier markers carry a run id (bar_<name>@<run>_<rank>), so markers left by a killed run are
      never counted by the next one; a step counts as done when one run has all NR markers of it. Directories written by hg_dist.py
      ("version 1" below: markers bar_<name>_<rank>) are honoured only through their complete s2done / s3done sets, whose outputs are
      self-contained.
  (2) grouped reads: stage 3 and the cross step read a contiguous range of target labels from each block in one pread per file (one pread
      per file per block per label would be about 2e6 small reads per rank at n = 40, about 1 ms each on a parallel file system). Each
      rank owns a contiguous chunk of labels instead of every NR-th label. The per-label arrays are the same; only the order in which
      the cross sums are added changes (X agrees to rounding, about 1e-17).
  (3) a fresh w1 file per c-slice (w1_<s>.mm), removed after the slice is consumed: overwriting the previous slice in place can run at a
      third of the fresh-write speed on a parallel file system.
Ranks synchronize through marker files in WORK (no MPI): rank HG_RANK of HG_NRANK, run id HG_RUN (default SLURM_JOB_ID.SLURM_STEP_ID; it
must differ between two starts in the same WORK, or markers of the first start are counted by the second).
Environment that changes values (rounding or draws): W1F16, PHASE16, FUSE, HG_GROW (no effect in hgt_dist.py), HG_XSYM, HG_FTAU. I/O only: W1SLICES, HG_IO_THREADS,
HG_GROUP_BYTES, HG_PIPE, HG_DIRECT (0 where the file system has no O_DIRECT). Resume tests only: HG_DIE_AT, HG_DIE_RANK.
usage (library): X, info = run(C, P1, P2, m, R, seed, xp, dtype, work)      X[i, j] = Re<w3_i|M|w3_j>"""
import os, sys, time, glob, mmap, resource, numpy as np
from concurrent.futures import ThreadPoolExecutor
from hg_gpu import Engine
from hg_gpu2 import TWO_PI_16
from hg_dist import _pread, Raw, W1File, EngineD

RANK = int(os.environ.get("HG_RANK", os.environ.get("SLURM_PROCID", "0"))); NR = int(os.environ.get("HG_NRANK", os.environ.get("SLURM_NTASKS", "1")))
RUN = os.environ.get("HG_RUN") or (os.environ.get("SLURM_JOB_ID", "local") + "." + os.environ.get("SLURM_STEP_ID", "0"))
GROUP_BYTES = float(os.environ.get("HG_GROUP_BYTES", "4e9"))     # bytes of sample data one grouped read may hold per rank
NIO = int(os.environ.get("HG_IO_THREADS", "16")); IOP = ThreadPoolExecutor(NIO); BG = ThreadPoolExecutor(1)   # I/O workers; one background task
CH = 64 << 20                                                    # bytes per threaded read piece
DIRECT = os.environ.get("HG_DIRECT", "1") == "1"; ALIGN = 4096   # w1 through O_DIRECT from page-aligned (pinned) host buffers

def _pread_mt(fd, n, off, out=None):
    """n bytes at off into a uint8 array (fresh, or out), read in CH pieces by the I/O threads (several times faster than one large pread)"""
    out = np.empty(n, np.uint8) if out is None else out; mv = memoryview(out)
    def rd(a):
        b = min(n, a + CH); got = a
        while got < b:
            k = os.preadv(fd, [mv[got:b]], off + got)
            if k == 0: raise EOFError(f"short read at {off + got}")
            got += k
    list(IOP.map(rd, range(0, n, CH))); return out

def hostbuf(n):
    """page-aligned host array of n bytes and its owner: pinned (fast GPU copies) when cupy is there, else anonymous mmap"""
    try:
        import cupy as cp; m = cp.cuda.alloc_pinned_memory(n); a = np.frombuffer(m, np.uint8, n)
        if a.ctypes.data % ALIGN == 0: return a, m
    except Exception: pass
    m = mmap.mmap(-1, n); return np.frombuffer(m, np.uint8, n), m

class W1T(W1File):
    """W1File with the same byte layout; rows written and read by the I/O threads. With HG_DIRECT (default) and rows a multiple of 4 KiB,
    a second descriptor opened with O_DIRECT moves rows between disk and two alternating page-aligned host buffers (on a
    parallel file system, buffered writes from 64 threads per node gave 1.3 GB/s at high system CPU load, O_DIRECT 6.2 GiB/s)"""
    def __init__(self, path, dt, shp, create=False):
        super().__init__(path, dt, shp, create); self.fdd, self.bufs, self.k = None, None, 0
        if not create and DIRECT and self.row % ALIGN == 0:
            try: self.fdd = os.open(path, os.O_RDWR | os.O_DIRECT)
            except OSError: self.fdd = None
    def buf(self, shape, dtype):
        """the next of two page-aligned host buffers (a buffer is reused two calls later: the caller has finished with it by then)"""
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if self.bufs is None or self.bufs[0][0].size < n: self.bufs = [hostbuf(n) for _ in range(2)]
        a = self.bufs[self.k % 2][0][:n].view(dtype).reshape(shape); self.k += 1; return a
    def put(self, al, blk):                                     # blk[c] -> (c, al), one pwrite per c row, rows in parallel
        blk = np.ascontiguousarray(blk, dtype=self.dt); fd = self.fdd if self.fdd is not None and blk.ctypes.data % ALIGN == 0 else self.fd
        def wr(c):
            b = memoryview(blk[c].reshape(-1).view(np.uint8)); off = (c * self.NA + al) * self.row; done = 0
            while done < len(b):
                try: done += os.pwrite(fd, b[done:], off + done)
                except OSError:
                    if fd == self.fd: raise
                    done += os.pwrite(self.fd, b[done:], off + done)   # O_DIRECT refused: this piece buffered
        list(IOP.map(wr, range(blk.shape[0])))
    def get(self, c):
        n = self.NA * self.row
        if self.fdd is None: return _pread_mt(self.fd, n, c * n).view(self.dt).reshape(self.shp[1:])
        return _pread_mt(self.fdd, n, c * n, self.buf((n,), np.uint8)).view(self.dt).reshape(self.shp[1:])
    def flush(self):
        os.fsync(self.fd)
        if self.fdd is not None: os.fsync(self.fdd)
    def close(self):
        os.close(self.fd)
        if self.fdd is not None: os.close(self.fdd)
        self.fdd = self.bufs = None

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} r{RANK} rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f}G]", *a, flush=True)

def _die(name):                                                 # resume gate only: HG_DIE_AT=<step> HG_DIE_RANK=<rank> ends that rank there
    if os.environ.get("HG_DIE_AT") == name and os.environ.get("HG_DIE_RANK", "0") == str(RANK): print(f"@@DIE@@ {name} r{RANK}", flush=True); os._exit(9)

def barrier(work, name, timeout=8 * 3600):
    open(os.path.join(work, f"bar_{name}@{RUN}_{RANK}"), "w").close(); t0 = time.time()
    while len(glob.glob(os.path.join(work, f"bar_{name}@{RUN}_*"))) < NR:
        if time.time() - t0 > timeout: raise TimeoutError(f"barrier {name}@{RUN}: {len(glob.glob(os.path.join(work, f'bar_{name}@{RUN}_*')))} of {NR}")
        time.sleep(0.5)
    _die(name)

def complete(work, name, legacy=False):
    """True if one run left all NR markers of step name (legacy: also the version-1 set bar_<name>_0 .. bar_<name>_{NR-1})"""
    runs = {}
    for p in glob.glob(os.path.join(work, f"bar_{name}@*_*")):
        r = os.path.basename(p)[len(f"bar_{name}@"):].rsplit("_", 1)[0]; runs[r] = runs.get(r, 0) + 1
    if any(v >= NR for v in runs.values()): return True
    return legacy and all(os.path.exists(os.path.join(work, f"bar_{name}_{k}")) for k in range(NR))

def _save(path, arr):                                           # atomic np.save: temp file then rename
    tmp = path + ".tmp"
    with open(tmp, "wb") as f: np.save(f, arr); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

KEYS = (("lh", np.uint32), ("vh", None), ("ll", np.uint32), ("pl", np.uint16))

class Store:
    """append-only sample blocks of one (stage, replica, writer rank), files as hg_dist.Store (lh, vh, ll, pl, meta/oh/ol .npy).
    ckpt(s) records sizes and index after a finished slice; Store(..., resume=s) cuts the files back to checkpoint s (-1: empty)."""
    def __init__(self, path, dt, resume=-1):
        self.path, self.dt, self.n, self.idx = path, np.dtype(dt), [0, 0], []
        if resume >= 0:
            z = np.load(f"{path}.ck{resume}.npz"); self.n = [int(z["n"][0]), int(z["n"][1])]
            self.idx = [(int(g), int(h0), int(hn), int(l0), int(ln), float(t), oh, ol) for (g, h0, hn, l0, ln, t), oh, ol in zip(z["meta"], z["oh"], z["ol"])]
        sz = {"lh": 4 * self.n[0], "vh": self.dt.itemsize * self.n[0], "ll": 4 * self.n[1], "pl": 2 * self.n[1]}
        self.f = {}
        for k, _ in KEYS:
            p = f"{path}.{k}"                                   # create without O_APPEND: Lustre gives append-created files one stripe
            if not os.path.exists(p): open(p, "wb").close()
            os.truncate(p, sz[k]); self.f[k] = open(p, "ab")
    def add(self, g, lh, vh, ll, pl, tau, nm, No):
        o = np.arange(No + 1, dtype=np.uint32)
        oh = np.searchsorted(lh >> np.uint32(nm), o); ol = np.searchsorted(ll >> np.uint32(nm), o)
        for k, a in (("lh", lh), ("vh", vh.astype(self.dt)), ("ll", ll), ("pl", pl)): self.f[k].write(np.ascontiguousarray(a).tobytes())
        self.idx.append((g, self.n[0], lh.size, self.n[1], ll.size, tau, oh, ol)); self.n[0] += lh.size; self.n[1] += ll.size
    def _arrays(self):
        meta = np.array([(g, h0, hn, l0, ln, t) for g, h0, hn, l0, ln, t, _, _ in self.idx], dtype=np.float64).reshape(-1, 6)
        if not self.idx: return meta, np.zeros((0, 0), np.int64), np.zeros((0, 0), np.int64)
        return meta, np.array([q[6] for q in self.idx]), np.array([q[7] for q in self.idx])
    def _sync(self):
        for f in self.f.values(): f.flush(); os.fsync(f.fileno())
    def ckpt(self, s):
        self._sync(); meta, oh, ol = self._arrays(); tmp = f"{self.path}.ck{s}.npz.tmp"
        with open(tmp, "wb") as f: np.savez(f, n=np.array(self.n), meta=meta, oh=oh, ol=ol); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, f"{self.path}.ck{s}.npz")
    def close(self):
        self._sync()
        for f in self.f.values(): f.close()
        meta, oh, ol = self._arrays(); _save(f"{self.path}.oh.npy", oh); _save(f"{self.path}.ol.npy", ol); _save(f"{self.path}.meta.npy", meta)

class Reader:
    """all writers of one (stage, replica); span(g, o0, o1) reads labels o0..o1-1 of block g with one pread per file"""
    def __init__(self, work, tag, dt):
        self.b = {}; self.bytes = 0
        for p in sorted(glob.glob(os.path.join(work, f"{tag}_w*.meta.npy"))):
            base = p[:-len(".meta.npy")]; meta = np.load(p); oh = np.load(base + ".oh.npy"); ol = np.load(base + ".ol.npy")
            mm = {}
            for k, d in KEYS:
                d = dt if d is None else d; s = os.path.getsize(f"{base}.{k}"); self.bytes += s
                mm[k] = Raw(f"{base}.{k}", d) if s else np.zeros(0, d)
            for i, (g, h0, hn, l0, ln, t) in enumerate(meta): self.b[int(g)] = (mm, int(h0), int(l0), float(t), oh[i], ol[i], int(hn), int(ln))
    def blocks(self): return sorted(self.b)
    def norm2(self, g):
        mm, h0, l0, t, oh, ol, hn, ln = self.b[g]; v = np.asarray(mm["vh"][h0:h0 + hn])
        return float(np.square(v.real, dtype=np.float64).sum() + np.square(v.imag, dtype=np.float64).sum()) + t * t * ln
    def span(self, g, o0, o1):
        mm, h0, l0, t, oh, ol, hn, ln = self.b[g]; a, b, c, d = h0 + int(oh[o0]), h0 + int(oh[o1]), l0 + int(ol[o0]), l0 + int(ol[o1])
        return (np.asarray(mm["lh"][a:b]), np.asarray(mm["vh"][a:b]), np.asarray(mm["ll"][c:d]), np.asarray(mm["pl"][c:d]), t,
                np.asarray(oh[o0:o1 + 1], dtype=np.int64) - int(oh[o0]), np.asarray(ol[o0:o1 + 1], dtype=np.int64) - int(ol[o0]))

PIPE = os.environ.get("HG_PIPE", "1") == "1"                  # host halves of assemble one label ahead, sample writes in the background
GROW = os.environ.get("HG_GROW", "1") == "1"                  # stage 2a: forward half of B1 on the growing support of the a-row input
PRE = ThreadPoolExecutor(2); ADD = ThreadPoolExecutor(1)      # prep workers; one ordered writer for Store.add
def read_spans(rd, blocks, o0, o1):                           # one grouped read: [(g, span)] for labels o0..o1-1
    return list(zip(blocks, IOP.map(lambda g: rd.span(g, o0, o1), blocks)))
class Adder:
    """Store.add calls in submission order on the ADD thread, at most one pending (HG_PIPE); wait() before ckpt/close"""
    def __init__(self): self.f = None
    def add(self, st, *a):
        if not PIPE: st.add(*a); return
        self.wait(); self.f = ADD.submit(st.add, *a)
    def wait(self):
        if self.f is not None: f, self.f = self.f, None; f.result()

XSYM_ON = os.environ.get("HG_XSYM", "1") == "1"              # cross step: M only on replicas 1..R-1, X symmetrized (M = W Z W^dagger)
FTAU = os.environ.get("HG_FTAU", "1") == "1"                  # fused tau bisection (same 60 steps, same bracket; sums in another order)
_TCK = []
class Engine3(EngineD):
    def tau_for(self, x, target):
        """hg_gpu.Engine.tau_for without the float64 copy and the per-step temporaries: one fused reduction over |x| per bisection step"""
        xp = self.xp
        if xp is np or not FTAU: return super().tau_for(x, target)
        if not _TCK: _TCK.append(xp.ReductionKernel("T y, float64 it", "float64 c", "min(1.0, (double)y * it)", "a + b", "c = a", "0", "hg_tau_count"))
        k = _TCK[0]; a = xp.abs(x); amax = float(a.max()); rows = int(np.gcd(a.size, 4096))
        if rows < 64: return super().tau_for(x, target)            # a ReductionKernel to one scalar runs on a single block: split into rows
        if target >= int(xp.count_nonzero(a)) or amax == 0: return 0.0
        a = a.reshape(rows, -1)
        lo, hi = amax * 1e-12, max(amax, float(a.sum(dtype=xp.float64)) / target)
        for _ in range(60):
            t = (lo * hi) ** 0.5; c = float(k(a, 1.0 / t, axis=1).sum())
            lo, hi = (t, hi) if c > target else (lo, t)
        return hi
    def prep(self, segs):
        """host half of assemble (numpy only, safe in a worker thread): concatenated indices, hi values, phases, (tau, count) list"""
        nm = self.nm; mk = np.uint32((1 << nm) - 1); I, V, L, P, T = [], [], [], [], []
        for g, lh, vh, ll, pl, t in segs:
            if lh.size: I.append((lh & mk).astype(np.int64) | (g << nm)); V.append(vh)
            if ll.size: L.append((ll & mk).astype(np.int64) | (g << nm)); P.append(pl); T.append((t, ll.size))
        if not I and not L: return None
        return np.concatenate(I + L), (np.concatenate(V) if V else None), (np.concatenate(P) if P else None), T
    def upload(self, h):
        """device half of assemble: same operations and order as hg_dist.EngineD.gather"""
        if h is None: return None
        xp = self.xp; I, V, P, T = h; idx = xp.asarray(I); parts, nn = [], 0.0
        if V is not None: vh = xp.asarray(V); parts.append(vh); nn += float(xp.sum(xp.abs(vh).astype(xp.float64) ** 2))
        if P is not None:
            tv = xp.repeat(xp.asarray(np.array([t for t, _ in T])), [int(c) for _, c in T])
            parts.append((tv * xp.exp(1j * TWO_PI_16 * xp.asarray(P).astype(xp.float64))).astype(self.dt)); nn += sum(t * t * c for t, c in T)
        return idx, (parts[0] if len(parts) == 1 else xp.concatenate(parts)), nn
    def assemble(self, segs):
        """hg_dist.EngineD.gather on already-read segments [(g, lh, vh, ll, pl, t)] in block order -> device (index, values), |values|^2"""
        return self.upload(self.prep(segs))
    def gather_range(self, rd, blocks, o0, o1, sp=None):
        """yield (o, gather result) for labels o0..o1-1, reading each block once (sp: spans already read by read_spans).
        HG_PIPE: the host half of label o+1 is built in a worker thread while the caller works on label o"""
        if sp is None: t0 = time.time(); sp = read_spans(rd, blocks, o0, o1); _tick("read", t0)
        def segs(i):
            out = []
            for g, (lh, vh, ll, pl, t, ohs, ols) in sp:
                a, b, c, d = ohs[i], ohs[i + 1], ols[i], ols[i + 1]; out.append((g, lh[a:b], vh[a:b], ll[c:d], pl[c:d], t))
            return out
        nxt = PRE.submit(lambda: self.prep(segs(0))) if PIPE and o1 > o0 else None
        for o in range(o0, o1):
            i = o - o0; t0 = time.time()
            if PIPE:
                h = nxt.result(); nxt = PRE.submit(lambda i=i: self.prep(segs(i + 1))) if o + 1 < o1 else None; out = self.upload(h)
            else: out = self.assemble(segs(i))
            _tick("asm", t0, self.xp); yield o, out
    # --- stage 2a with a growing support (HG_GROW) ------------------------------------------------------------------------------------
    def grow_plan(self, P):
        """B1 on an a-row input |c = 0> (x) phi0[a]: in a Hi layout whose c qubits are ordered by first touch (Pauli string first, then the
        fused groups of U_hi in application order), the vector before the c qubit at slot t is touched lives on the first 2^(nm + t)
        entries, so each forward fused pass runs on a prefix (n of the kernel = 2^(k_pass - K)). Same groups, same matrices up to the
        order of the qubits inside a group (sums in another order: agrees with B to rounding). Returns None when FUSE is off."""
        fz = self.gt.fz
        if fz is None: return None
        from hg_fuse import fuse, flat
        from hg_block import local_ops
        from google_circ import PX, PY, PZ
        H = self.H; nm, kH = self.nm, self.kH; Hi = H.S["Hi"]; Pm = (PX, PY, PZ)
        pj = [j for j, q in enumerate(Hi) if P is not None and P[q]]
        # Pauli string on the c qubits of |c = 0>: Z is 1 there; X, Y flip the qubit (Y with a factor i). The flipped set F is handled in a
        # frame X^F: B v = s X^F [(X^F P X^F) (X^F U X^F)^dag Xb (X^F U X^F)] (|0> (x) P_mid phi), Xb commutes with X^F. So no c qubit is
        # touched by the Pauli string; gates on F qubits get conjugated by X, the closing Pauli on F becomes X P X, the row index gets XOR F.
        F = [j for j in pj if j >= nm and P[Hi[j]] in (1, 2)]; s = 1j ** sum(1 for j in F if P[Hi[j]] == 2)
        order = []
        for qs, _ in fuse(flat(H.opsH, False), fz.K):
            order += [j for j in qs if j >= nm and j not in order]
        order += [j for j in range(nm, kH) if j not in order]
        pos = list(range(nm)) + [0] * (kH - nm)
        for t, j in enumerate(order): pos[j] = nm + t
        ops2 = local_ops(H.C, H.C["d"], len(H.C["moments"]), [Hi[pos.index(j)] for j in range(kH)])
        Fp = {pos[j] for j in F}; I2 = np.eye(2)
        def cj(o):                                              # X-conjugate a gate on the flipped qubits (2q index 2 bit(a) + bit(b))
            if o[0] == "1q": return o if o[2] not in Fp else ("1q", PX @ o[1] @ PX, o[2])
            K2 = np.kron(PX if o[2] in Fp else I2, PX if o[3] in Fp else I2)
            return o if not (Fp & {o[2], o[3]}) else ("2q", K2 @ o[1] @ K2, o[2], o[3])
        ops2 = [[cj(o) for o in mm] for mm in ops2]
        k = nm; ks = []
        for qs, _ in fuse(flat(ops2, False), fz.K): k = max(k, max(qs) + 1); ks.append(k)
        fm = sum(1 << (pos[j] - nm) for j in F); rows = np.zeros(1 << self.nc, dtype=np.int64)
        for t in range(self.nc): rows |= ((np.arange(1 << self.nc) >> t) & 1) << (pos[nm + t] - nm)
        pa0 = [(j, Pm[P[Hi[j]] - 1]) for j in pj if j < nm]                     # opening string: mid qubits only, on 2^nm
        pa1 = [(pos[j], (PX @ Pm[P[Hi[j]] - 1] @ PX) if j in F else Pm[P[Hi[j]] - 1]) for j in pj]   # closing string in the frame
        return dict(ops=ops2, ks=ks, s=s, pa0=pa0, pa1=pa1, bf=[pos[j] for j in H.bfH], rows=self.xp.asarray(rows ^ fm))
    def B1g(self, v, gp):
        """B1 on an a-row input (only v[:2^nm] nonzero) in the grow layout and flip frame (gp from grow_plan); rows of the result:
        v.reshape(NC, NM)[gp['rows']]"""
        from google_circ import PX
        g, fz, kH, nm = self.gt, self.gt.fz, self.kH, self.nm; plan = fz.plan(gp["ops"], False)
        if gp["s"] != 1: v[:1 << nm] *= gp["s"]
        for j, G in gp["pa0"]: g.g1(v, G, j, nm)
        for (nq, qs, U), k in zip(plan, gp["ks"]):
            n = 1 << (k - nq); fz.fn[nq](((n + 127) // 128,), (128,), (v, U, qs, np.int64(n)), shared_mem=0)
        for j in gp["bf"]: g.g1(v, PX, j, kH)
        g.run(v, gp["ops"], kH, True)
        for j, G in gp["pa1"]: g.g1(v, G, j, kH)

PROF = {}                                                       # seconds per sub-step of stage 3 and the cross step (timers only)
def _tick(k, t0, xp=None):
    if xp is not None and xp is not np: xp.cuda.get_current_stream().synchronize()
    t = time.time(); PROF[k] = PROF.get(k, 0.0) + t - t0; return t

def chunk(n):                                                   # this rank's contiguous labels
    return RANK * n // NR, (RANK + 1) * n // NR

def groups(lo, hi, per_label):
    k = max(1, min(hi - lo, int(GROUP_BYTES / max(per_label, 1.0))))
    return [(a, min(hi, a + k)) for a in range(lo, hi, k)]

def w1slices(work):
    """slice count of this value, fixed at its first start (file w1slices): a value resumed under another W1SLICES keeps its own slicing
    (its S2_s markers count slices of that size). A directory with stage 2 progress and no file is a pre-file value: HG_W1SLICES_LEGACY
    (default W1SLICES). Rank 0 decides and writes; the other ranks wait for the file."""
    fs = os.path.join(work, "w1slices"); S = int(os.environ.get("W1SLICES", "1"))
    if RANK == 0 and not os.path.exists(fs):
        if glob.glob(os.path.join(work, "bar_W1_*")) or glob.glob(os.path.join(work, "bar_S2*")) or glob.glob(os.path.join(work, "s2r*")):
            S = int(os.environ.get("HG_W1SLICES_LEGACY", S))
        open(fs + ".tmp", "w").write(str(S)); os.replace(fs + ".tmp", fs)
    t0 = time.time()
    while not os.path.exists(fs):
        if time.time() - t0 > 3600: raise TimeoutError(f"no {fs}")
        time.sleep(0.5)
    return int(open(fs).read())

def run(C, P1, P2, m, R, seed, xp, dt, work):
    os.makedirs(work, exist_ok=True); E = Engine3(C, xp, dt); nm, na, nc = E.nm, E.na, E.nc; NA, NC, NM = 1 << na, 1 << nc, 1 << nm
    f16 = os.environ.get("W1F16", "0") == "1"; sc = float(2.0 ** ((na + nc + nm) / 2)); tt = {}; t00 = time.time()
    S = w1slices(work); per = -(-NC // S); dtp = np.float16 if f16 else dt
    if complete(work, "s2done", legacy=True) or complete(work, "S2"):
        log("stage 2 found complete")
    else:
        done = [s for s in range(S) if complete(work, f"S2_{s}")]; s_ok = max(done) if done else -1
        if RANK == 0 and os.path.exists(os.path.join(work, "w1.mm")): os.remove(os.path.join(work, "w1.mm"))   # version-1 file
        st = [Store(os.path.join(work, f"s2r{r}_w{RANK}"), dt, resume=s_ok) for r in range(R)]
        log(f"stage 2 from slice {s_ok + 1} of {S}"); ph = E.phi0().reshape(NA, NM); gp = E.grow_plan(P1) if GROW else None; ad = Adder()
        if gp is not None: log(f"grow: forward passes on 2^{gp['ks'][0]}..2^{gp['ks'][-1]}, mean {np.mean([2.0 ** (k - E.kH) for k in gp['ks']]):.3f} of the block")
        for s_ in range(s_ok + 1, S):
            c0, c1 = s_ * per, min(NC, (s_ + 1) * per); shp = (c1 - c0, NA, NM, 2) if f16 else (c1 - c0, NA, NM); w1p = os.path.join(work, f"w1_{s_}.mm")
            t0 = time.time()
            if complete(work, f"W1_{s_}"): log(f"slice {s_}: w1 found complete")
            else:
                if RANK == 0:
                    if os.path.exists(w1p): os.remove(w1p)
                    W1File(w1p, dtp, shp, create=True)
                barrier(work, f"W1M_{s_}"); W1 = W1T(w1p, dtp, shp); fut = None; tw = 0.0
                if s_ == s_ok + 1: log(f"w1 {'O_DIRECT' if W1.fdd is not None else 'buffered'}, row {W1.row} B")
                for al in range(RANK, NA, NR):                  # stage 2a: rows of w1 in this c-slice; row al is written while B runs on the next
                    v = xp.zeros(1 << E.kH, dtype=dt); v[:NM] = ph[al]
                    if gp is None: E.B(v, P1); blk = v.reshape(NC, NM)[c0:c1]
                    else: E.B1g(v, gp); blk = v.reshape(NC, NM)[gp["rows"][c0:c1]]
                    if f16:
                        if float(xp.abs(blk).max()) * sc > 6e4: raise OverflowError("W1F16: scaled w1 entry above float16 range")
                        blk = xp.stack([(blk.real * sc).astype(xp.float16), (blk.imag * sc).astype(xp.float16)], axis=-1)
                    hb = W1.buf(blk.shape, blk.dtype)           # the buffer of row al - 2, whose write was waited for below
                    if xp is not np: blk.get(out=hb)
                    else: np.copyto(hb, blk)
                    del v, blk; tq = time.time()
                    if fut is not None: fut.result()
                    tw += time.time() - tq; fut = BG.submit(W1.put, al, hb)
                tq = time.time()
                if fut is not None: fut.result()
                tw += time.time() - tq; tt[f"2aw{s_}"] = round(tw, 1)
                W1.flush(); W1.close(); barrier(work, f"W1_{s_}")
            t1 = time.time(); W1 = W1T(w1p, dtp, shp); mine = list(range(c0 + (RANK - c0) % NR, c1, NR))
            nxt = BG.submit(W1.get, mine[0] - c0) if mine else None; trd = 0.0
            for ig, g in enumerate(mine):                       # stage 2b: M per c-block (g = RANK mod NR), R draws each; next row read ahead
                tq = time.time(); wh = nxt.result(); trd += time.time() - tq
                nxt = BG.submit(W1.get, mine[ig + 1] - c0) if ig + 1 < len(mine) else None   # into the other buffer
                w = xp.asarray(wh); del wh
                if xp is not np: xp.cuda.get_current_stream().synchronize()   # copy finished before that buffer is read into again
                v = ((w[..., 0].astype(xp.float32) + 1j * w[..., 1].astype(xp.float32)) / sc).astype(dt).reshape(-1) if f16 else w.reshape(-1)
                E.M(v); tau = 0.0 if m is None else E.tau_for(v, m * float(xp.vdot(v, v).real))
                for r in range(R): ad.add(st[r], g, *E.draw(v, tau, [seed, r, 2, g]), tau, nm, NA)
            W1.close(); ad.wait()
            for s in st: s.ckpt(s_)
            barrier(work, f"S2_{s_}")
            if RANK == 0: os.remove(w1p)
            tt[f"2a{s_}"], tt[f"2b{s_}"], tt[f"2br{s_}"] = round(t1 - t0, 1), round(time.time() - t1, 1), round(trd, 1)
            log(f"slice {s_} done: w1 {t1 - t0:.0f} s (write wait {tt.get(f'2aw{s_}', 0):.0f}), M+draw {time.time() - t1:.0f} s (read wait {trd:.0f})")
        for s in st: s.close()
        barrier(work, "S2")
    if RANK == 0:
        for p in glob.glob(os.path.join(work, "w1*.mm")): os.remove(p)     # slices consumed (also after a kill between barrier and remove)
    t2 = time.time()
    if complete(work, "s3done", legacy=True) or complete(work, "S3"): log("stage 3 found complete")
    else:
        if not os.path.exists(os.path.join(work, "layout3")):  # first v3 pass over stage 3 here: drop any version-1 partial stage 3 files
            for p in glob.glob(os.path.join(work, f"s3r*_w{RANK}.*")): os.remove(p)
            barrier(work, "L3")
            if RANK == 0: open(os.path.join(work, "layout3"), "w").close()
        lo, hi = chunk(NA)
        for r in range(R):                                      # stage 3: B2 per a-block, contiguous chunk of a per rank, grouped reads
            base = os.path.join(work, f"s3r{r}_w{RANK}")
            if os.path.exists(base + ".meta.npy"): log(f"stage 3 replica {r} found complete"); continue
            rd = Reader(work, f"s2r{r}", dt); bl = rd.blocks(); tot = sum(rd.norm2(g) for g in bl); s3 = Store(base, dt); tr = time.time(); ad = Adder()
            gl = groups(lo, hi, rd.bytes / NA); fr = PRE.submit(read_spans, rd, bl, *gl[0]) if PIPE and gl else None
            for ig, (o0, o1) in enumerate(gl):
                sp = None
                if fr is not None:                              # next group's read runs while this group computes
                    t0 = time.time(); sp = fr.result(); _tick("read", t0); fr = PRE.submit(read_spans, rd, bl, *gl[ig + 1]) if ig + 1 < len(gl) else None
                for a_, gt in E.gather_range(rd, bl, o0, o1, sp):
                    if gt is None: continue
                    t0 = time.time(); hl, am, nn = gt; v = xp.zeros(1 << E.kH, dtype=dt); v[hl] = am; del gt, hl, am; E.B(v, P2); t0 = _tick("B2", t0, xp)
                    tau = 0.0 if m is None else E.tau_for(v, m * nn / tot); t0 = _tick("tau3", t0, xp)
                    d = E.draw(v, tau, [seed, r, 3, a_]); t0 = _tick("draw3", t0, xp); ad.add(s3, a_, *d, tau, nm, NC); del d; _tick("add3", t0)
                del sp
            ad.wait(); s3.close(); del rd; log(f"stage 3 replica {r} done in {time.time() - tr:.0f} s; so far {({k: round(v) for k, v in PROF.items()})}"); _die(f"s3r{r}")
        barrier(work, "S3")
    t3 = time.time(); xp_ = os.path.join(work, f"X_{RANK}.npy")
    if complete(work, "xdone", legacy=True) or complete(work, "X"): log("cross found complete")
    else:
        if os.path.exists(xp_): log("cross part found")
        else:
            rds = [Reader(work, f"s3r{r}", dt) for r in range(R)]; X = np.zeros((R, R)); lo, hi = chunk(NC); XSYM = R > 1 and XSYM_ON
            gl = groups(lo, hi, sum(rd.bytes for rd in rds) / NC)
            rdall = lambda o0, o1: [read_spans(rd, rd.blocks(), o0, o1) for rd in rds]
            fr = PRE.submit(rdall, *gl[0]) if PIPE and gl else None
            for ig, (o0, o1) in enumerate(gl):
                sps = [None] * R
                if fr is not None:
                    t0 = time.time(); sps = fr.result(); _tick("read", t0); fr = PRE.submit(rdall, *gl[ig + 1]) if ig + 1 < len(gl) else None
                gens = [E.gather_range(rd, rd.blocks(), o0, o1, sp) for rd, sp in zip(rds, sps)]
                for c in range(o0, o1):                         # cross: this rank's c-blocks
                    parts = [(lambda q: None if q is None else q[:2])(next(gn)[1]) for gn in gens]
                    for j in (range(1, R) if XSYM else range(R)):   # M is Hermitian: X[j, i] = X[i, j], so replica 0 needs no M
                        if parts[j] is None: continue
                        t0 = time.time(); vb = xp.zeros(1 << E.kL, dtype=dt); vb[parts[j][0]] = parts[j][1]; E.M(vb); t0 = _tick("Mx", t0, xp)
                        for i in range(R):
                            if ((i < j) if XSYM else (i != j or R == 1)) and parts[i] is not None: X[i, j] += float(xp.vdot(parts[i][1], vb[parts[i][0]]).real)
                        _tick("dot", t0)
            if XSYM: X = X + X.T                                 # upper triangle filled, diagonal unused for R > 1
            _save(xp_, X); del rds; log(f"cross done; {({k: round(v) for k, v in PROF.items()})}"); _die("Xpart")
        barrier(work, "X")
    t4 = time.time()
    X = sum(np.load(os.path.join(work, f"X_{k}.npy")) for k in range(NR))
    n2s = [sum(int(q[6] + q[7]) for q in Reader(work, f"s2r{r}", dt).b.values()) for r in range(R)]
    n3s = [sum(int(q[6] + q[7]) for q in Reader(work, f"s3r{r}", dt).b.values()) for r in range(R)]
    tt.update(s2=round(t2 - t00, 1), s3=round(t3 - t2, 1), x=round(t4 - t3, 1)); tt.update({f"p_{k}": round(v, 1) for k, v in PROF.items()}); PROF.clear()
    log(f"value done: {tt}")
    return X, dict(n2=n2s, n3=n3s, t=[tt["s2"], tt["s3"], tt["x"]], tt=tt)

def cleanup(work):
    """after every rank has read X: remove the value's data files; barrier markers (empty) stay, another rank may still poll them"""
    for p in glob.glob(os.path.join(work, "*")):
        if not os.path.basename(p).startswith("bar_"): os.remove(p)
