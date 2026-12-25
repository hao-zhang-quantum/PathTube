"""Dense measurement for the plaquette feature (lattices up to 4x4): expand a node-basis state into the site-ordered bare sector basis,
tabulate the Wilson line <f_M> and the doublon density per configuration.
Wilson line: per configuration f = mean over (hole, doublon) pairs at Manhattan distance M of the path-averaged product of S^z on the
path edges, averaged over all shortest paths; f = 0 without a pair; V_hd(M) = <f>.
Bare sector basis index = rank(su) * nS + rank(sd), su and sd the up and down occupation strings (bit s = site s), nS the number of strings
with N_up = N_dn bits. Cost: at 4x4 with 7 + 7 electrons the sector has 1.3e8 entries, so one float64 table takes 1 GB."""
import itertools, numpy as np
from mp_nodes import NodeSet
from mp_evolve import merge

class BareMap:
    def __init__(self, ns: NodeSet, NU, ND):
        assert NU == ND, "one string list for both spins"
        self.ns, Ls = ns, ns.Ls
        self.strs = np.array([s for s in range(1 << Ls) if bin(s).count("1") == NU], np.int64); self.nS = self.strs.size
        self.rank = -np.ones(1 << Ls, np.int64); self.rank[self.strs] = np.arange(self.nS)
        # site-order mode g (up: s, dn: Ls + s) -> node-contiguous position; inversion tables over 8-bit chunks of occ = su | sd << Ls
        newpos = np.empty(2 * Ls, int); p = 0
        for c in ns.nodes:
            for s in c: newpos[s] = p; newpos[Ls + s] = p + 1; p += 2
        nb = 2 * Ls; self.nch = (nb + 7) // 8; inv = np.zeros((nb, nb), np.int64)
        for i in range(nb):
            for j in range(i + 1, nb): inv[i, j] = newpos[i] > newpos[j]
        bitsof = np.array([[(x >> k) & 1 for k in range(8)] for x in range(256)], np.int64)
        self.Tin, self.Tx = [], {}
        for a in range(self.nch):
            blk = inv[8 * a:8 * a + 8, 8 * a:8 * a + 8]; blk = np.pad(blk, ((0, 8 - blk.shape[0]), (0, 8 - blk.shape[1])))
            self.Tin.append(np.einsum("xi,ij,xj->x", bitsof, blk, bitsof) & 1)
            for b in range(a + 1, self.nch):
                blk = inv[8 * a:8 * a + 8, 8 * b:8 * b + 8]; blk = np.pad(blk, ((0, 8 - blk.shape[0]), (0, 8 - blk.shape[1])))
                self.Tx[(a, b)] = (bitsof @ blk @ bitsof.T) & 1
        # node local bare index -> its occ bits (site order)
        self.occbits = []
        for c in ns.nodes:
            t = np.zeros(4 ** len(c), np.int64)
            for bl in range(4 ** len(c)):
                for k, s in enumerate(c): t[bl] |= (((bl >> 2 * k) & 1) << s) | (((bl >> 2 * k + 1) & 1) << (Ls + s))
            self.occbits.append(t)

    def reorder_sign(self, occ):
        ch = [(occ >> (8 * a)) & 255 for a in range(self.nch)]; par = np.zeros(occ.size, np.int64)
        for a in range(self.nch):
            par ^= self.Tin[a][ch[a]]
            for b in range(a + 1, self.nch): par ^= self.Tx[(a, b)][ch[a], ch[b]]
        return 1.0 - 2.0 * par

    def to_dense(self, nbasis, keys, amps, chunk=20000):
        """Node-basis sparse state -> dense bare sector vector (complex128, length nS**2)."""
        ns, Ls, nS = self.ns, self.ns.Ls, self.nS; out = np.zeros(nS * nS, complex)
        cols = [nbasis._table(W) for W in nbasis.W]            # column l of W_c: local bare components
        for s in range(0, keys.size, chunk):
            L = ns.unpack(keys[s:s + chunk]); occ = np.zeros(L.shape[0], np.int64); a = amps[s:s + chunk].copy()
            src = np.arange(L.shape[0])                       # row of L each partial product came from
            for c in range(L.shape[1]):
                rows, vals = cols[c]; lc = L[src, c]; r, v = rows[lc], vals[lc]
                occ = (occ[:, None] | self.occbits[c][r]).ravel(); a = (a[:, None] * v).ravel(); src = np.repeat(src, r.shape[1])
                keep = a != 0; occ, a, src = occ[keep], a[keep], src[keep]
            su, sd = occ & ((1 << Ls) - 1), occ >> Ls; idx = self.rank[su] * nS + self.rank[sd]
            assert np.all(self.rank[su] >= 0) and np.all(self.rank[sd] >= 0), "state left the (N_up, N_dn) sector"
            a = a * self.reorder_sign(occ)
            out += np.bincount(idx, weights=a.real, minlength=nS * nS) + 1j * np.bincount(idx, weights=a.imag, minlength=nS * nS)
        return out

    def gather_on_keys(self, nbasis, dense, keys, chunk=20000):
        """Transpose of to_dense: amplitudes <x|dense> of a dense bare sector vector on the given node-basis configurations x
        (<x| = prod_c <l_c| expanded on the local bare index with conj(W_c), times the reorder sign)."""
        ns, Ls, nS = self.ns, self.ns.Ls, self.nS; out = np.zeros(keys.size, complex)
        cols = [nbasis._table(W) for W in nbasis.W]
        for s in range(0, keys.size, chunk):
            L = ns.unpack(keys[s:s + chunk]); occ = np.zeros(L.shape[0], np.int64); w = np.ones(L.shape[0], complex)
            src = np.arange(L.shape[0])
            for c in range(L.shape[1]):
                rows, vals = cols[c]; lc = L[src, c]; r, v = rows[lc], vals[lc]
                occ = (occ[:, None] | self.occbits[c][r]).ravel(); w = (w[:, None] * v.conj()).ravel(); src = np.repeat(src, r.shape[1])
                keep = w != 0; occ, w, src = occ[keep], w[keep], src[keep]
            su, sd = occ & ((1 << Ls) - 1), occ >> Ls; idx = self.rank[su] * nS + self.rank[sd]
            ok = (self.rank[su] >= 0) & (self.rank[sd] >= 0)
            contrib = np.where(ok, w * self.reorder_sign(occ) * dense[np.where(ok, idx, 0)], 0)
            out[s:s + chunk] = np.bincount(src, weights=contrib.real, minlength=L.shape[0]) + 1j * np.bincount(src, weights=contrib.imag, minlength=L.shape[0])
        return out

    def node_basis_of_dense(self, nbasis, psi, tol=0.0):
        """Inverse map (small lattices only): dense bare sector vector -> node-basis sparse state (keys, amps)."""
        ns, Ls, nS = self.ns, self.ns.Ls, self.nS; nz = np.flatnonzero(np.abs(psi) > tol)
        su, sd = self.strs[nz // nS], self.strs[nz % nS]; occ = su | (sd << Ls); a = psi[nz] * self.reorder_sign(occ)
        # local bare indices per node, then rotate node by node into the basis: amplitude on basis l = sum_b conj(W[b, l]) a_b
        Lb = np.stack([sum((((su >> s) & 1) << (2 * k)) | (((sd >> s) & 1) << (2 * k + 1)) for k, s in enumerate(c)) for c in ns.nodes], 1)
        keys, amps = ns.pack(Lb), a
        for c in range(len(ns.nodes)):
            Wd = nbasis.W[c].conj().T; rows, vals = nbasis._table(Wd)
            L = ns.unpack(keys); r, v = rows[L[:, c]], vals[L[:, c]]
            base = keys & ~(((1 << ns.bits[c]) - 1) << ns.shift[c])
            keys = (base[:, None] | (r << ns.shift[c])).ravel(); amps = (amps[:, None] * v).ravel(); keep = amps != 0
            keys, amps = merge(keys[keep], amps[keep])
        return keys, amps

def wilson_tables(Lx, Ly, strs, Ms, dtype=np.float64, return_g=False):
    """f_M on the dense bare sector basis (rank(su) * nS + rank(sd)); same definition as ftab() of tests/sw_common.py, any lattice.
    return_g: also g_M = 1 where the configuration has at least one (hole, doublon) pair at distance M (the pair indicator of
    the two-pass source (f_M - V g_M) psi, V = <f>/<g>; see mp_twopass.py)."""
    outg = {}
    Ls = Lx * Ly; nS = strs.size; occ = ((strs[:, None] >> np.arange(Ls)) & 1).astype(np.int8)    # (nS, Ls)
    out = {}
    for M in Ms:
        Ssum = np.zeros((nS, nS), np.float64); C = np.zeros((nS, nS), np.float64)
        for i in range(Ls):
            for j in range(Ls):
                xi, yi, xj, yj = i % Lx, i // Lx, j % Lx, j // Lx; nx, ny = abs(xj - xi), abs(yj - yi)
                if nx + ny != M: continue
                sx, sy = (xj > xi) - (xj < xi), (yj > yi) - (yj < yi); ew = {}; npth = 0
                for mk in range(1 << (nx + ny)):
                    if bin(mk).count("1") != nx: continue
                    npth += 1; x, y = xi, yi
                    for st in range(nx + ny):
                        u0 = y * Lx + x
                        if (mk >> st) & 1: x += sx
                        else: y += sy
                        w = y * Lx + x; e = (min(u0, w), max(u0, w)); ew[e] = ew.get(e, 0) + 1
                hole = np.outer(1 - occ[:, i], 1 - occ[:, i]).astype(bool); dbl = np.outer(occ[:, j], occ[:, j]).astype(bool)
                mask = hole & dbl
                if not mask.any(): continue
                sz = lambda s: 0.5 * (occ[:, s][:, None].astype(np.float64) - occ[:, s][None, :])
                Ssum += mask * sum((c / npth) * sz(a) * sz(b) for (a, b), c in ew.items()); C += mask
        out[M] = np.where(C > 0, Ssum / np.maximum(C, 1), 0.0).ravel().astype(dtype); outg[M] = (C > 0).ravel().astype(dtype)
    return (out, outg) if return_g else out

def doublon_density(Lx, Ly, strs):
    Ls = Lx * Ly; occ = ((strs[:, None] >> np.arange(Ls)) & 1).astype(np.int8)
    return (occ.astype(np.float64) @ occ.T.astype(np.float64)).ravel() / Ls   # n_d per configuration: |su & sd| / Ls
