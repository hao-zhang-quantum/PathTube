"""Dense 4x4 node frames: the whole sector with 7 up and 7 down electrons (1.3e8 entries) in the node bases of one partition. Used by
measure_dumps.py and by gate M2 (mp/gpu/tests). Module only.
Frame(nodes): per-entry local bare indices over the sector, reorder signs (site order <-> node-contiguous order), and per node / per
local block the grouped entry indices that make a node rotation a dense matmul. rdm_bases(amps) also records occupations.
PARTS: named partitions; every node holds whole dimers of the initial state DIM. U_FRAME (default 8): the U of ham_bases()."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "ref"))
from mp_nodes import NodeSet, local_hamiltonian, canonical_eigh, local_numbers
from mp_measure import BareMap
Lx = Ly = 4; Ls = 16; N = 7
idx = lambda x, y: y * Lx + x
bonds = [(idx(x, y), idx(x + 1, y)) for y in range(Ly) for x in range(Lx - 1)] + [(idx(x, y), idx(x, y + 1)) for y in range(Ly - 1) for x in range(Lx)]
DIM = [[2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [14, 15]]
PARTS = {"site": [[s] for s in range(Ls)],
         "dimer": DIM + [[0], [1], [12], [13]],
         "plaq": [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]],
         # a mixed partition as on 5x5: 3-site nodes, 2x2 plaquettes, a lone dimer
         "mixed": [[0, 4, 5], [1, 2, 3], [6, 7, 10, 11], [8, 9, 12, 13], [14, 15]]}
U = float(os.environ.get("U_FRAME", "8"))

def blocks_of(node):
    nums = local_numbers(node); out = {}
    for b, q in enumerate(nums): out.setdefault(q, []).append(b)
    return out                                                # q -> ascending local bare indices of the block

class Frame:
    """One partition: per-entry local bare indices (n_entries x n_nodes) for the whole sector, reorder signs, block tables."""
    def __init__(self, nodes):
        self.occ = {}; self.ns = NodeSet(Lx, Ly, nodes, bonds); self.bm = BareMap(self.ns, N, N); nS = self.bm.nS
        i = np.arange(nS * nS, dtype=np.int64); su = self.bm.strs[i // nS]; sd = self.bm.strs[i % nS]
        self.L = np.empty((i.size, len(nodes)), np.int16)
        for c, node in enumerate(nodes):
            v = np.zeros(i.size, np.int64)
            for k, s in enumerate(node): v |= ((su >> s) & 1) << (2 * k) | ((sd >> s) & 1) << (2 * k + 1)
            self.L[:, c] = v
        self.sign = self.bm.reorder_sign(su | (sd << Ls)); del su, sd, i
        self.blocks = [blocks_of(node) for node in nodes]
        # per node: entries grouped by (rest of key, block), sorted so each group is a contiguous full block vector
        self.groups = []
        for c in range(len(nodes)):
            rest = np.zeros(self.L.shape[0], np.int64)
            for c2 in range(len(nodes)):
                if c2 != c: rest = rest * (4 ** len(nodes[c2])) + self.L[:, c2]
            per_q = {}
            for q, bl in self.blocks[c].items():
                pos = -np.ones(4 ** len(nodes[c]), np.int64); pos[bl] = np.arange(len(bl))
                sel = np.flatnonzero(pos[self.L[:, c]] >= 0)
                o = np.lexsort((pos[self.L[sel, c]], rest[sel])); per_q[q] = sel[o].reshape(-1, len(bl))
            self.groups.append(per_q); del rest

    def rotate(self, amps, Ws, inverse=False):
        """amps on entries in the local bare basis (forward) or node basis (inverse); Ws[c][q] = |q| x |q| unitary block."""
        a = amps.copy(); order = range(len(Ws)) if not inverse else reversed(range(len(Ws)))
        for c in order:
            for q, g in self.groups[c].items():
                W = Ws[c][q]; X = a[g]                         # columns of W = basis states on the block's local bare indices
                a[g] = X @ W.T if inverse else X @ W.conj()     # forward: <w|x> = sum_p conj(w_p) x_p ; inverse: x_p = sum_l W[p, l] chi_l
        return a

    def rdm_bases(self, amps):
        out = []
        for c in range(len(self.groups)):
            d = {}
            for q, g in self.groups[c].items():
                X = amps[g]; rho = X.T @ X.conj(); e, V = canonical_eigh(rho); d[q] = V[:, ::-1]; self.occ.setdefault(c, {})[q] = e[::-1]
            out.append(d)
        return out

    def ham_bases(self):
        out = []
        for c, node in enumerate(self.ns.nodes):
            h = local_hamiltonian(node, bonds, U); d = {}
            for q, bl in self.blocks[c].items(): _, V = canonical_eigh(h[np.ix_(bl, bl)]); d[q] = V
            out.append(d)
        return out
