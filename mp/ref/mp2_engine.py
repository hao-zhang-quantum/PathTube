"""Python reference of the plaquette engine (sparse state, CPU): configurations are products of node states over arbitrary nodes
(2x2 plaquettes, L-shapes, dimers, single sites), in co-moving node bases (eigenvectors of each node's reduced density matrix, per local
(n_up, n_dn) block), with a cap on the candidates. The CUDA engine mp/gpu implements the same step; gate M2 compares the two.
Use as a module: eng = MPEngine(NodeSet(...), U); keys, amps, lost, kept_modes = eng.step(keys, amps, dt, K, midcap).

Index convention: node c's basis states are labelled by the local bare indices of their block, in ascending order: basis column j of
block q carries the label bl[q][j] (the j-th local bare index of q). Keys pack these labels exactly like NodeSet.pack, so a configuration
in the node bases and a bare configuration share one index space (the dense 4x4 frames of mp/tools/frame4x4.py use it too).
Basis W[c][q]: |q| x |q| unitary, columns = basis states on the block's local bare indices (node-contiguous fermion order, mp_nodes).

One step:
  1. B1 = the previous step's B2 (first step: node rdm bases of the initial state; reuse_b1 = False re-diagonalizes at every step start).
  2. Taylor series of exp(-i H dt) in B1: every term = (one-node terms: node Hamiltonians; two-node terms: inter-node hops with the
     node parities between) applied to the previous term, then cut to its `midcap` largest entries; stops when |term| < tol |psi|.
  3. B2 = node rdm bases of the propagated state; rotate into B2; optional node-mode selection (mode_eps); keep the K largest; renormalize.
"""
import numpy as np
from mp_nodes import NodeSet, local_hamiltonian, local_create, canonical_eigh, local_numbers
from mp_evolve import merge, select, select_q

def blocks_of(node):
    out = {}
    for b, q in enumerate(local_numbers(node)): out.setdefault(q, []).append(b)
    return out                                                # q -> ascending local bare indices

class MPEngine:
    def __init__(self, ns: NodeSet, U, t_hop=1.0):
        self.ns, self.U, self.t = ns, U, t_hop
        self.blocks = [blocks_of(c) for c in ns.nodes]
        self.qof = []; self.pos = []                          # per node: local index -> block id, position in block
        for c, bl in zip(ns.nodes, self.blocks):
            d = 4 ** len(c); qo = np.empty(d, object); po = np.empty(d, np.int64)
            for q, idx in bl.items():
                for j, b in enumerate(idx): qo[b] = q; po[b] = j
            self.qof.append(qo); self.pos.append(po)
        self.W = [{q: np.eye(len(idx), dtype=complex) for q, idx in bl.items()} for bl in self.blocks]
        self.h0 = [local_hamiltonian(c, ns.bonds, U, t_hop) for c in ns.nodes]
        self.hops = []                                        # bare-local factors of every inter-node hop term
        for a, b in ns.inter:
            for p, q in ((a, b), (b, a)):
                for sp in (0, 1): self.hops.append(ns.hop_factors(p, q, sp))
        self.occ = None
        self.started = False; self.reuse_b1 = True              # B1 = previous step's B2 (re-diagonalizing at the step start
                                                                # spreads a K-sparse state over ~K x 36^nodes configurations)
        self.tiekey = None                                    # optional function keys -> tie labels for select_q (default: ties by key)

    # ---- basis-dependent operator tables ---------------------------------------------------------------------------------------
    def to_basis(self, c, M):
        """d x d bare-local operator of node c -> the same in node c's basis (labels = local indices of the blocks)."""
        d = M.shape[0]; out = np.zeros((d, d), complex)
        for qo, io in self.blocks[c].items():
            for qi, ii in self.blocks[c].items():
                blk = M[np.ix_(io, ii)]
                if np.any(blk): out[np.ix_(io, ii)] = self.W[c][qo].conj().T @ blk @ self.W[c][qi]
        return out

    @staticmethod
    def table(M, tol=1e-14):
        nz = [np.flatnonzero(np.abs(M[:, l]) > tol) for l in range(M.shape[1])]; k = max(1, max(len(z) for z in nz))
        rows = np.zeros((M.shape[1], k), np.int64); vals = np.zeros((M.shape[1], k), complex)
        for l, z in enumerate(nz): rows[l, :len(z)] = z; vals[l, :len(z)] = M[z, l]
        return rows, vals

    def build_terms(self):
        ns = self.ns; self.one = [self.table(self.to_basis(c, self.h0[c])) for c in range(len(ns.nodes))]
        self.par = [np.array([(-1.0) ** bin(b).count("1") for b in range(4 ** len(c))]) for c in ns.nodes]   # basis keeps parity
        self.two = []
        for ca, Ma, cb, Mb, between in self.hops:
            self.two.append((ca, self.table(self.to_basis(ca, Ma)), cb, self.table(self.to_basis(cb, Mb)), np.array(between, int)))

    # ---- H on a sparse state ---------------------------------------------------------------------------------------------------
    def applyH(self, keys, amps, chunk=4000):
        ns = self.ns; acc_k, acc_a = keys[:0], amps[:0]
        for s in range(0, keys.size, chunk):
            k_, a_ = keys[s:s + chunk], amps[s:s + chunk]; L = ns.unpack(k_); outk, outa = [], []
            for c, (r, v) in enumerate(self.one):
                lc = L[:, c]; base = k_ & ~(((1 << ns.bits[c]) - 1) << ns.shift[c])
                nk = base[:, None] | (r[lc] << ns.shift[c]); na = a_[:, None] * v[lc]; m = na != 0; outk.append(nk[m]); outa.append(na[m])
            for ca, (ra, va), cb, (rb, vb), between in self.two:
                la, lb = L[:, ca], L[:, cb]; sign = np.ones(k_.size)
                for k in between: sign = sign * self.par[k][L[:, k]]
                base = k_ & ~(((1 << ns.bits[ca]) - 1) << ns.shift[ca]) & ~(((1 << ns.bits[cb]) - 1) << ns.shift[cb])
                nk = base[:, None, None] | (ra[la][:, :, None] << ns.shift[ca]) | (rb[lb][:, None, :] << ns.shift[cb])
                na = (-self.t) * (a_ * sign)[:, None, None] * va[la][:, :, None] * vb[lb][:, None, :]; m = na != 0
                outk.append(nk[m]); outa.append(na[m])
            ck, ca_ = merge(np.concatenate(outk), np.concatenate(outa))
            acc_k, acc_a = merge(np.concatenate([acc_k, ck]), np.concatenate([acc_a, ca_]))
        return acc_k, acc_a

    # ---- co-moving bases --------------------------------------------------------------------------------------------------------
    def rdm_rotations(self, keys, amps):
        """Per node and block: R (|q| x |q|) whose columns are the rdm eigenvectors in the CURRENT basis coordinates (descending)."""
        ns = self.ns; L = ns.unpack(keys); Rs = []; self.occ = []; self.Vnew = [dict(w) for w in self.W]   # empty blocks keep their basis
        for c in range(len(ns.nodes)):
            rest = keys & ~(((1 << ns.bits[c]) - 1) << ns.shift[c]); lc = L[:, c]; Rc = {}; oc = {}
            for q, idx in self.blocks[c].items():
                sel = np.flatnonzero(np.isin(lc, idx))
                if sel.size == 0: Rc[q] = np.eye(len(idx), dtype=complex); oc[q] = np.zeros(len(idx)); continue
                u, g = np.unique(rest[sel], return_inverse=True); X = np.zeros((u.size, len(idx)), complex)
                X[g, self.pos[c][lc[sel]]] = amps[sel]
                # canonicalize in LOCAL BARE coordinates, so that degenerate rdm subspaces (product-of-singlet states) get the same gauge in
                # every implementation (dense frame4x4.Frame, CUDA engine); R = W^dag V_bare expresses the new basis in the current one
                Wq = self.W[c][q]; rho_b = Wq @ (X.T @ X.conj()) @ Wq.conj().T
                e, Vb = canonical_eigh(rho_b); Rc[q] = Wq.conj().T @ Vb[:, ::-1]; oc[q] = e[::-1]; self.Vnew[c][q] = Vb[:, ::-1]
            Rs.append(Rc); self.occ.append(oc)
        return Rs

    def rotate(self, keys, amps, Rs):
        """Express the state in the bases W R (new coefficients R^dag c per node), update W."""
        ns = self.ns
        for c in range(len(ns.nodes)):
            d = 4 ** len(ns.nodes[c]); Rfull = np.zeros((d, d), complex)          # label -> label map, block diagonal
            for q, idx in self.blocks[c].items(): Rfull[np.ix_(idx, idx)] = Rs[c][q]
            r, v = self.table(Rfull.conj().T)                                       # column l (old label) -> new labels
            L = ns.unpack(keys); lc = L[:, c]; base = keys & ~(((1 << ns.bits[c]) - 1) << ns.shift[c])
            nk = base[:, None] | (r[lc] << ns.shift[c]); na = amps[:, None] * v[lc]; m = na != 0
            keys, amps = merge(nk[m], na[m])
            for q in self.blocks[c]: self.W[c][q] = self.Vnew[c][q]     # the eigensolver's unitary V, not W R: rounding would make W drift from unitary
        return keys, amps

    def mode_select(self, keys, amps, eps):
        """Drop configurations that use a node mode with occupation < eps (occupations of the last rdm_rotations)."""
        ns = self.ns; L = ns.unpack(keys); keep = np.ones(keys.size, bool); kept = []
        for c in range(len(ns.nodes)):
            o = np.zeros(4 ** len(ns.nodes[c]))
            for q, idx in self.blocks[c].items(): o[idx] = self.occ[c][q]
            keep &= o[L[:, c]] >= eps; kept.append(int((o >= eps).sum()))
        return keys[keep], amps[keep], kept

    # ---- the step ---------------------------------------------------------------------------------------------------------------
    def step(self, keys, amps, dt, K, midcap=None, mode_eps=0.0, tol=1e-13):
        if not self.started or not self.reuse_b1:                                                     # B1
            keys, amps = self.rotate(keys, amps, self.rdm_rotations(keys, amps))
        self.started = True; self.build_terms()
        n_in = np.vdot(amps, amps).real; outk, outa = [keys], [amps]; tk, ta = keys, amps
        for k in range(1, 80):
            tk, ta = self.applyH(tk, ta); ta = ta * (-1j * dt / k)
            if midcap: sel = select_q(np.abs(ta), midcap, self.tiekey(tk) if self.tiekey else None); tk, ta = tk[sel], ta[sel]
            outk.append(tk); outa.append(ta)
            if np.sqrt(np.vdot(ta, ta).real) < tol * np.sqrt(n_in): break
        else: raise RuntimeError("Taylor did not converge")
        keys, amps = merge(np.concatenate(outk), np.concatenate(outa)); n0 = np.vdot(amps, amps).real
        keys, amps = self.rotate(keys, amps, self.rdm_rotations(keys, amps))                         # B2
        kept = None
        if mode_eps > 0: keys, amps, kept = self.mode_select(keys, amps, mode_eps)
        sel = select_q(np.abs(amps), K, self.tiekey(keys) if self.tiekey else None); keys, amps = keys[sel], amps[sel]; n1 = np.vdot(amps, amps).real
        return keys, amps / np.sqrt(n1), 1.0 - n1 / n0, kept
