#!/usr/bin/env python3
"""Hourglass (waist) engine, one value on several GPUs with everything large on disk: first version. hg_dist3.py replaces its run() (resume,
grouped reads) and imports the file access (_pread, Raw, W1File) and the draws (EngineD) from here.
Same chain, estimator and thresholds as hg_gpu2.py; what changes is where the data live and who computes what:
  - w1 (exact) is one file in WORK (fp16 pairs with W1F16=1): rank r computes B on the a-rows a = r mod nr and writes them;
  - stage 2: rank r takes the c-blocks c = r mod nr, applies M, draws R samples, and appends each block to its own sample files;
  - stage 3: rank r takes a = r mod nr, gathers that a from every c-block of every rank's w2 files (segment offsets per block),
    applies B2, draws, appends to its w3 files; cross: rank r takes c = r mod nr and adds its part of X = Re<w_i|M|w_j>.
  Host memory per rank is one dense block plus one gather, independent of m; disk holds w1 (4.4 TB at n = 40, fp16) and the samples.
Random draws: one generator per (replica, stage, block), seeded from (seed, replica, stage, block), so results do not depend on nr.
All file access is explicit os.pread / os.pwrite (no memory maps), because some cluster file systems have no shared writable mmap (Errno 38).
Ranks synchronize through marker files in WORK (no MPI needed): rank HG_RANK of HG_NRANK (defaults SLURM_PROCID / SLURM_NTASKS).
Environment: HG_RANK, HG_NRANK, W1F16, PHASE16, W1SLICES (the w1 file holds 1 / W1SLICES of the c-rows at a time), FUSE.
usage (library): X, info = run(C, P1, P2, m, R, seed, xp, dtype, work)   -> X on every rank (each reads the partial sums of all ranks)"""
import os, time, glob, numpy as np
from hg_gpu import Engine
from hg_gpu2 import TWO_PI_16

RANK = int(os.environ.get("HG_RANK", os.environ.get("SLURM_PROCID", "0"))); NR = int(os.environ.get("HG_NRANK", os.environ.get("SLURM_NTASKS", "1")))

def barrier(work, name, timeout=6 * 3600):
    open(os.path.join(work, f"bar_{name}_{RANK}"), "w").close(); t0 = time.time()
    while len(glob.glob(os.path.join(work, f"bar_{name}_*"))) < NR:
        if time.time() - t0 > timeout: raise TimeoutError(f"barrier {name}: {len(glob.glob(os.path.join(work, f'bar_{name}_*')))} of {NR}")
        time.sleep(0.5)

def _pread(fd, n, off):
    """n bytes at off, looping over short reads"""
    buf = bytearray(n); mv = memoryview(buf); got = 0
    while got < n:
        k = os.preadv(fd, [mv[got:]], off + got)
        if k == 0: raise EOFError(f"short read {got}/{n} at {off}")
        got += k
    return buf

class Raw:
    """read-only 1-D view of a raw file through os.pread: r[a:b] -> ndarray; the descriptor closes with the object"""
    def __init__(self, path, dt): self.dt = np.dtype(dt); self.fd = os.open(path, os.O_RDONLY)
    def __getitem__(self, sl):
        a, b = sl.start or 0, sl.stop
        return np.frombuffer(_pread(self.fd, (b - a) * self.dt.itemsize, a * self.dt.itemsize), self.dt) if b > a else np.zeros(0, self.dt)
    def __del__(self):
        try: os.close(self.fd)
        except Exception: pass

class W1File:
    """w1 on disk, shape (per, NA, row...) C order, through os.pwrite / os.pread; created at full size by truncate (sparse)"""
    def __init__(self, path, dt, shp, create=False):
        self.dt, self.shp = np.dtype(dt), shp; self.row = int(np.prod(shp[2:])) * self.dt.itemsize; self.NA = shp[1]
        if create:
            with open(path, "wb") as f: f.truncate(int(np.prod(shp)) * self.dt.itemsize)
        self.fd = os.open(path, os.O_RDWR) if not create else None
    def put(self, al, blk):                                     # blk[c] -> (c, al)
        blk = np.ascontiguousarray(blk, dtype=self.dt)
        for c in range(blk.shape[0]):
            b = memoryview(blk[c].reshape(-1).view(np.uint8)); off = (c * self.NA + al) * self.row; done = 0
            while done < len(b): done += os.pwrite(self.fd, b[done:], off + done)
    def get(self, c):                                           # row c, shape (NA, row...)
        n = self.NA * self.row; return np.frombuffer(_pread(self.fd, n, c * n), self.dt).reshape(self.shp[1:])
    def flush(self): os.fsync(self.fd)
    def close(self): os.close(self.fd)

class Store:
    """append-only sample blocks of one (stage, replica, writer rank): raw files lh (uint32), vh (complex64/128), ll (uint32), pl (uint16)
    plus an index row per block: block, hi start, hi count, lo start, lo count, tau, and segment offsets by the other label"""
    def __init__(self, path, dt): self.path, self.dt, self.n = path, dt, [0, 0]; self.f = {k: open(f"{path}.{k}", "ab") for k in ("lh", "vh", "ll", "pl")}; self.idx = []
    def add(self, g, lh, vh, ll, pl, tau, nm, No):
        o = np.arange(No + 1, dtype=np.uint32)
        oh = np.searchsorted(lh >> np.uint32(nm), o); ol = np.searchsorted(ll >> np.uint32(nm), o)
        for k, a in (("lh", lh), ("vh", vh.astype(self.dt)), ("ll", ll), ("pl", pl)): self.f[k].write(np.ascontiguousarray(a).tobytes())
        self.idx.append((g, self.n[0], lh.size, self.n[1], ll.size, tau, oh, ol)); self.n[0] += lh.size; self.n[1] += ll.size
    def close(self):
        for f in self.f.values(): f.close()
        np.save(f"{self.path}.meta.npy", np.array([(g, h0, hn, l0, ln, t) for g, h0, hn, l0, ln, t, _, _ in self.idx], dtype=np.float64).reshape(-1, 6))
        np.save(f"{self.path}.oh.npy", np.array([oh for *_, oh, _ in self.idx]).reshape(len(self.idx), -1))
        np.save(f"{self.path}.ol.npy", np.array([ol for *_, ol in self.idx]).reshape(len(self.idx), -1))

class Reader:
    """all writers of one (stage, replica): block g -> (pread views, offsets); seg(g, o) gives hi (index, values) and lo (index, phases, tau)"""
    def __init__(self, work, tag, dt):
        self.b = {}
        for p in sorted(glob.glob(os.path.join(work, f"{tag}_w*.meta.npy"))):
            base = p[:-len(".meta.npy")]; meta = np.load(p); oh = np.load(base + ".oh.npy"); ol = np.load(base + ".ol.npy")
            mm = {k: (Raw(f"{base}.{k}", d) if os.path.getsize(f"{base}.{k}") else np.zeros(0, d))
                  for k, d in (("lh", np.uint32), ("vh", dt), ("ll", np.uint32), ("pl", np.uint16))}
            for i, (g, h0, hn, l0, ln, t) in enumerate(meta): self.b[int(g)] = (mm, int(h0), int(l0), float(t), oh[i], ol[i], int(hn), int(ln))
    def blocks(self): return sorted(self.b)
    def norm2(self, g):
        mm, h0, l0, t, oh, ol, hn, ln = self.b[g]; v = np.asarray(mm["vh"][h0:h0 + hn])
        return float(np.square(v.real, dtype=np.float64).sum() + np.square(v.imag, dtype=np.float64).sum()) + t * t * ln
    def seg(self, g, o):
        mm, h0, l0, t, oh, ol, hn, ln = self.b[g]
        return (np.asarray(mm["lh"][h0 + oh[o]:h0 + oh[o + 1]]), np.asarray(mm["vh"][h0 + oh[o]:h0 + oh[o + 1]]),
                np.asarray(mm["ll"][l0 + ol[o]:l0 + ol[o + 1]]), np.asarray(mm["pl"][l0 + ol[o]:l0 + ol[o + 1]]), t)

class EngineD(Engine):
    def draw(self, x, tau, seedv):
        """unbiased compression of a dense device block with its own generator -> host (lh, vh, ll, pl); PHASE16 as hg_gpu2"""
        xp = self.xp; h = (lambda y: y.get()) if xp is not np else (lambda y: y)
        rng = xp.random.default_rng(np.random.SeedSequence(seedv).generate_state(1)[0]) if xp is not np else np.random.default_rng(seedv)
        a = xp.abs(x)
        if tau <= 0: hi = a > 0; lo = xp.zeros(x.size, dtype=bool)
        else:
            u = rng.random(x.size, dtype=xp.float64) if xp is not np else rng.random(x.size)
            hi = a >= tau; lo = (~hi) & (u * tau < a)
        ih = xp.flatnonzero(hi); il = xp.flatnonzero(lo); vh = x[ih]
        if os.environ.get("PHASE16", "0") == "1":
            pl = (xp.rint(xp.angle(x[il]).astype(xp.float64) / TWO_PI_16).astype(xp.int64) % 65536).astype(xp.uint16); llx = il
        else:                                                   # no phase packing: the sampled small entries go to the hi part, modulus tau
            ih = xp.concatenate([ih, il]); vh = xp.concatenate([vh, x[il] * (tau / a[il])]); o = xp.argsort(ih); ih, vh = ih[o], vh[o]
            llx = xp.zeros(0, dtype=xp.int64); pl = xp.zeros(0, dtype=xp.uint16)
        return h(ih).astype(np.uint32), h(vh), h(llx).astype(np.uint32), h(pl)
    def gather(self, rd, blocks, o):
        """entries with other label o from the blocks of one reader, as device (target-local index, values), plus |values|^2"""
        xp, nm = self.xp, self.nm; mk = np.uint32((1 << nm) - 1); I, V, L, P, T = [], [], [], [], []
        for g in blocks:
            lh, vh, ll, pl, t = rd.seg(g, o)
            if lh.size: I.append((lh & mk).astype(np.int64) | (g << nm)); V.append(vh)
            if ll.size: L.append((ll & mk).astype(np.int64) | (g << nm)); P.append(pl); T.append((t, ll.size))
        if not I and not L: return None
        idx = xp.asarray(np.concatenate(I + L)); parts, nn = [], 0.0
        if V: vh = xp.asarray(np.concatenate(V)); parts.append(vh); nn += float(xp.sum(xp.abs(vh).astype(xp.float64) ** 2))
        if P:
            tv = xp.repeat(xp.asarray(np.array([t for t, _ in T])), [int(c) for _, c in T])
            parts.append((tv * xp.exp(1j * TWO_PI_16 * xp.asarray(np.concatenate(P)).astype(xp.float64))).astype(self.dt)); nn += sum(t * t * c for t, c in T)
        return idx, (parts[0] if len(parts) == 1 else xp.concatenate(parts)), nn

def run(C, P1, P2, m, R, seed, xp, dt, work):
    os.makedirs(work, exist_ok=True); E = EngineD(C, xp, dt); nm, na, nc = E.nm, E.na, E.nc; NA, NC, NM = 1 << na, 1 << nc, 1 << nm
    f16 = os.environ.get("W1F16", "0") == "1"; sc = float(2.0 ** ((na + nc + nm) / 2)); T = [time.time()]
    S = int(os.environ.get("W1SLICES", "1")); per = -(-NC // S)     # W1SLICES: the w1 file holds NC / S c-rows; B is recomputed per slice
    shp, dtp = ((per, NA, NM, 2) if f16 else (per, NA, NM)), (np.float16 if f16 else dt); w1p = os.path.join(work, "w1.mm")
    if RANK == 0: W1File(w1p, dtp, shp, create=True)
    barrier(work, "w1made"); W1 = W1File(w1p, dtp, shp)
    ph = E.phi0().reshape(NA, NM); st = [Store(os.path.join(work, f"s2r{r}_w{RANK}"), dt) for r in range(R)]; T2 = [0.0, 0.0]
    for s_ in range(S):
        c0, c1 = s_ * per, min(NC, (s_ + 1) * per); t0 = time.time()
        for al in range(RANK, NA, NR):                          # stage 2a: rows of w1 in this c-slice
            v = xp.zeros(1 << E.kH, dtype=dt); v[:NM] = ph[al]; E.B(v, P1); blk = v.reshape(NC, NM)[c0:c1]
            if f16:
                if float(xp.abs(blk).max()) * sc > 6e4: raise OverflowError("W1F16: scaled w1 entry above float16 range")
                blk = xp.stack([(blk.real * sc).astype(xp.float16), (blk.imag * sc).astype(xp.float16)], axis=-1)
            W1.put(al, blk.get() if xp is not np else blk)
        W1.flush(); barrier(work, f"w1done{s_}"); t1 = time.time(); T2[0] += t1 - t0
        for g in range(c0 + (RANK - c0) % NR, c1, NR):          # stage 2b: M per c-block (g = RANK mod NR), R draws each
            w = xp.asarray(W1.get(g - c0)); v = ((w[..., 0].astype(xp.float32) + 1j * w[..., 1].astype(xp.float32)) / sc).astype(dt).reshape(-1) if f16 else w.reshape(-1)
            E.M(v); tau = 0.0 if m is None else E.tau_for(v, m * float(xp.vdot(v, v).real))
            for r in range(R): st[r].add(g, *E.draw(v, tau, [seed, r, 2, g]), tau, nm, NA)
        barrier(work, f"s2b{s_}"); T2[1] += time.time() - t1   # nobody overwrites the slice before every rank has read it
    for s in st: s.close()
    W1.close(); del W1; barrier(work, "s2done"); T.append(T[0] + T2[0]); T.append(T[1] + T2[1])
    if RANK == 0: os.remove(w1p)
    for r in range(R):                                          # stage 3: B2 per a-block
        rd = Reader(work, f"s2r{r}", dt); bl = rd.blocks(); tot = sum(rd.norm2(g) for g in bl); s3 = Store(os.path.join(work, f"s3r{r}_w{RANK}"), dt)
        for a_ in range(RANK, NA, NR):
            gt = E.gather(rd, bl, a_)
            if gt is None: continue
            hl, am, nn = gt; v = xp.zeros(1 << E.kH, dtype=dt); v[hl] = am; del gt, hl, am; E.B(v, P2)
            tau = 0.0 if m is None else E.tau_for(v, m * nn / tot); s3.add(a_, *E.draw(v, tau, [seed, r, 3, a_]), tau, nm, NC)
        s3.close(); del rd
    barrier(work, "s3done"); T.append(time.time())
    rds = [Reader(work, f"s3r{r}", dt) for r in range(R)]; X = np.zeros((R, R))
    for c in range(RANK, NC, NR):                               # cross: rank's c-blocks
        parts = [(lambda q: None if q is None else q[:2])(E.gather(rd, rd.blocks(), c)) for rd in rds]
        for j in range(R):
            if parts[j] is None: continue
            vb = xp.zeros(1 << E.kL, dtype=dt); vb[parts[j][0]] = parts[j][1]; E.M(vb)
            for i in range(R):
                if (i != j or R == 1) and parts[i] is not None: X[i, j] += float(xp.vdot(parts[i][1], vb[parts[i][0]]).real)
    np.save(os.path.join(work, f"X_{RANK}.npy"), X); barrier(work, "xdone"); T.append(time.time())
    X = sum(np.load(p) for p in glob.glob(os.path.join(work, "X_*.npy")))
    n2s = [sum(int(q[6] + q[7]) for q in Reader(work, f"s2r{r}", dt).b.values()) for r in range(R)]
    n3s = [sum(int(q[6] + q[7]) for q in rd.b.values()) for rd in rds]
    return X, dict(n2=n2s, n3=n3s, t=[round(b - a, 1) for a, b in zip(T, T[1:])])

def cleanup(work):
    """after every rank has passed the barrier that follows reading X: remove the value's data files. The barrier marker files (empty)
    stay, because another rank may still be polling them; the directory is left with only those."""
    for p in glob.glob(os.path.join(work, "*")):
        if not os.path.basename(p).startswith("bar_"): os.remove(p)
