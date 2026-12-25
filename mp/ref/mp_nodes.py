"""Fermionic NODE operators of the plaquette feature (independent of time evolution): the partition of the lattice into nodes, local
creation operators, node Hamiltonians, inter-node hop factors with their signs, and the reproducible eigensolver. Shared by the
Python references (mp_evolve.py, mp2_engine.py) and the tools; mp/gpu/mp_host.hpp is its C++ port.

Conventions
- Lattice sites s = y*Lx + x. A node is a list of sites. Local modes of a node: site k of the node -> local bits 2k (up), 2k+1 (dn);
  local bare index b = sum of occupied local bits, local dimension d = 4**len(node).
- Global fermion order = NODE-CONTIGUOUS: node 0's local modes (in local-bit order), then node 1's, ... Under this order
  c+_{c,mu} = (prod_{k<c} P_k) (x) C+_{c,mu}, with P_k the node parity and C+_{c,mu} the local creation operator carrying the local
  Jordan-Wigner string over local modes below mu. Hence for a hop c+_{c,mu} c_{c',nu}:
    c < c' : node c gets C+_mu P_c, nodes strictly between get P_k, node c' gets C_nu
    c > c' : node c' gets P_c' C_nu, nodes strictly between get P_k, node c gets C+_mu
  (checked against the site-ordered sparse operator by tests/gate_signs.py).
- The bare order of the exact references and of the dense vectors is SITE-ORDERED: all up modes by site, then all dn modes.
  reorder_sign() gives the sign between the two orders for a bare configuration.
- Node bases: a d x d unitary U_c whose COLUMNS are the basis states in the local bare index, block diagonal in the local (n_up, n_dn).
  Node-basis operator = U_c^dag O U_c."""
import numpy as np

def popc(v): return bin(v).count("1")

def local_dim(node): return 4 ** len(node)

def local_numbers(node):
    """(n_up, n_dn) of every local bare index."""
    n = len(node)
    return [(sum((b >> 2 * k) & 1 for k in range(n)), sum((b >> 2 * k + 1) & 1 for k in range(n))) for b in range(4 ** n)]

def local_create(node, k, spin):
    """C+ for local site k, spin (0 up, 1 dn): matrix on the local bare index, with the local JW string over lower local bits."""
    d = local_dim(node); mu = 2 * k + spin; C = np.zeros((d, d))
    for b in range(d):
        if not (b >> mu) & 1: C[b | (1 << mu), b] = (-1) ** popc(b & ((1 << mu) - 1))
    return C

def local_parity(node):
    return np.diag([(-1.0) ** popc(b) for b in range(local_dim(node))])

def local_hamiltonian(node, bonds, U, t_hop=1.0):
    """Node Hamiltonian: -t sum_{intra-node bonds, spin} (c+_i c_j + h.c.) + U sum_k n_k,up n_k,dn, on the local bare index."""
    d = local_dim(node); h = np.zeros((d, d))
    for a, b in bonds:
        if a in node and b in node:
            ka, kb = node.index(a), node.index(b)
            for sp in (0, 1):
                ca, cb = local_create(node, ka, sp), local_create(node, kb, sp)
                h += -t_hop * (ca @ cb.T + cb @ ca.T)
    for b in range(d):
        h[b, b] += U * sum(((b >> 2 * k) & 1) * ((b >> 2 * k + 1) & 1) for k in range(len(node)))
    return h

def canonical_eigh(A, tol=1e-9):
    """eigh with a reproducible basis: inside every degenerate cluster (eigenvalues within tol * scale) the vectors are rotated to
    diagonalize a fixed generic diagonal, then every column gets its largest component (lowest index on ties) real positive.
    Plain eigh leaves degenerate subspaces in an arbitrary, BLAS-thread-dependent basis, which breaks bitwise reproducibility of everything downstream."""
    e, V = np.linalg.eigh(A); V = V.astype(complex); n = len(e); scale = max(1.0, np.max(np.abs(e))) if n else 1.0
    gen = np.diag(np.sqrt(np.arange(2, n + 2, dtype=float)))          # fixed, non-degenerate
    i = 0
    while i < n:
        j = i + 1
        while j < n and e[j] - e[j - 1] < tol * scale: j += 1
        if j - i > 1:
            Vc = V[:, i:j]; _, R = np.linalg.eigh(Vc.conj().T @ gen @ Vc); V[:, i:j] = Vc @ R
        i = j
    for c in range(n):
        k = int(np.argmax(np.abs(V[:, c]) > np.max(np.abs(V[:, c])) * (1 - 1e-9)))  # first index within 1e-9 of the max
        V[:, c] *= np.exp(-1j * np.angle(V[k, c]))
    return e, V

def block_eigenbasis(node, M, descending=False):
    """Unitary whose columns are eigenvectors of the Hermitian M inside each local (n_up, n_dn) block (so it keeps the quantum numbers),
    in the reproducible basis of canonical_eigh."""
    d = local_dim(node); W = np.zeros((d, d), complex); nums = local_numbers(node)
    for q in sorted(set(nums)):
        ix = [b for b in range(d) if nums[b] == q]; _, V = canonical_eigh(M[np.ix_(ix, ix)])
        W[np.ix_(ix, ix)] = V[:, ::-1] if descending else V
    return W

class NodeSet:
    """A partition of the lattice into nodes, with every local table the evolution and the measurement need."""
    def __init__(self, Lx, Ly, nodes, bonds):
        self.Lx, self.Ly, self.Ls = Lx, Ly, Lx * Ly
        self.nodes = [list(c) for c in nodes]; self.bonds = list(bonds)
        assert sorted(s for c in self.nodes for s in c) == list(range(self.Ls)), "nodes must partition the sites"
        self.node_of = {s: i for i, c in enumerate(self.nodes) for s in c}
        self.dims = [local_dim(c) for c in self.nodes]
        self.bits = [int(np.ceil(np.log2(d))) for d in self.dims]          # key packing: node i occupies bits [shift_i, shift_i + bits_i)
        self.shift = np.concatenate([[0], np.cumsum(self.bits)[:-1]]).astype(np.int64)
        assert sum(self.bits) <= 63, "configuration key must fit in int64"
        self.parity = [np.array([(-1.0) ** popc(b) for b in range(d)]) for d in self.dims]   # P_k on the local bare index
        self.inter = [(a, b) for a, b in self.bonds if self.node_of[a] != self.node_of[b]]
        self.intra = [(a, b) for a, b in self.bonds if self.node_of[a] == self.node_of[b]]

    def pack(self, L):
        """L: (m, n_nodes) int array of local indices -> int64 keys."""
        key = np.zeros(L.shape[0], np.int64)
        for i in range(len(self.nodes)): key |= L[:, i].astype(np.int64) << self.shift[i]
        return key

    def unpack(self, key):
        return np.stack([(key >> self.shift[i]) & ((1 << self.bits[i]) - 1) for i in range(len(self.nodes))], axis=1)

    def hop_factors(self, a, b, spin):
        """c+_{a,spin} c_{b,spin} as (node_a, matrix_a, node_b, matrix_b, between): node-local matrices on the local BARE index and the list
        of nodes strictly between that carry the parity. Requires a, b in different nodes."""
        ca, cb = self.node_of[a], self.node_of[b]; assert ca != cb
        Ca = local_create(self.nodes[ca], self.nodes[ca].index(a), spin)
        Cb = local_create(self.nodes[cb], self.nodes[cb].index(b), spin).T
        Pa, Pb = np.diag(self.parity[ca]), np.diag(self.parity[cb])
        if ca < cb: Ma, Mb = Ca @ Pa, Cb
        else: Ma, Mb = Ca, Pb @ Cb
        lo, hi = min(ca, cb), max(ca, cb)
        return ca, Ma, cb, Mb, list(range(lo + 1, hi))

    # ---- bare (site-ordered) <-> node-local -------------------------------------------------------------------------------------
    def local_of_bare(self, su, sd):
        """Site-ordered up / dn occupation strings -> list of local bare indices, one per node."""
        out = []
        for c in self.nodes:
            b = 0
            for k, s in enumerate(c): b |= ((su >> s) & 1) << (2 * k) | ((sd >> s) & 1) << (2 * k + 1)
            out.append(b)
        return out

    def bare_of_local(self, locs):
        su = sd = 0
        for c, b in zip(self.nodes, locs):
            for k, s in enumerate(c): su |= ((b >> 2 * k) & 1) << s; sd |= ((b >> 2 * k + 1) & 1) << s
        return su, sd

    def reorder_sign(self, su, sd):
        """|su, sd> in site order (ups ascending by site, then dns ascending) = sign * |same occupations> in node-contiguous order."""
        newpos = {}
        p = 0
        for c in self.nodes:
            for s in c: newpos[(s, 0)] = p; newpos[(s, 1)] = p + 1; p += 2
        occ = [newpos[(s, 0)] for s in range(self.Ls) if (su >> s) & 1] + [newpos[(s, 1)] for s in range(self.Ls) if (sd >> s) & 1]
        inv = sum(1 for i in range(len(occ)) for j in range(i + 1, len(occ)) if occ[i] > occ[j])
        return (-1) ** inv

def vbs_local_vectors(ns: NodeSet, up_sites=(), dn_sites=()):
    """Product state of nearest-neighbour singlets and single electrons, one local vector per node (local bare index): a 2-site node holds the singlet
    (c+_{a up} c+_{b dn} - c+_{a dn} c+_{b up})|0> (a, b = its sites in node order), a 1-site node holds an up or dn electron if listed,
    else is empty (hole). Every node factor is even except single electrons; a global sign is irrelevant."""
    vecs = []
    for c in ns.nodes:
        d = local_dim(c); v = np.zeros(d); vac = np.zeros(d); vac[0] = 1.0
        if len(c) == 2:
            v = local_create(c, 0, 0) @ local_create(c, 1, 1) @ vac - local_create(c, 0, 1) @ local_create(c, 1, 0) @ vac
            v /= np.linalg.norm(v)
        elif len(c) == 1:
            s = c[0]; assert not (s in up_sites and s in dn_sites)
            v = local_create(c, 0, 0) @ vac if s in up_sites else (local_create(c, 0, 1) @ vac if s in dn_sites else vac)
        else: raise ValueError("vbs_local_vectors: nodes of 1 or 2 sites")
        vecs.append(v)
    return vecs
