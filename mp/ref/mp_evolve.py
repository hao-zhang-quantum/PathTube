"""Fixed-basis reference of the plaquette feature: sparse state over products of node states and one Strang time step, with the node
bases fixed to the eigenvectors of the node Hamiltonians. Driver: run_mp.py. Its merge() and select_q() are also used by the co-moving
reference mp2_engine.py.

State: keys (int64, node local indices packed by NodeSet.pack, each index = position in the node BASIS) and complex amplitudes.
Node basis: eigenvectors of the node Hamiltonian inside each local (n_up, n_dn) block; node energies E_c[l].
H = H0 + V. H0 = sum of node Hamiltonians: diagonal in the node basis, E_x = sum_c E_c[l_c]. V = inter-node hopping,
V = -t sum_{inter-node bonds <a,b>, spin} (c+_a c_b + c+_b c_a), each term = node matrices (U^dag M U) on two nodes x node parities
between (mp_nodes.hop_factors).
Step (Strang): psi <- e^{-i H0 dt/2} T_p(e^{-i V dt}) e^{-i H0 dt/2} psi, T_p = Taylor series to order p, where each Taylor term is
kept to its `midcap` largest entries before the next V; then keep the m largest |amplitude| and renormalize (lost weight recorded)."""
import numpy as np
from mp_nodes import NodeSet, local_hamiltonian, block_eigenbasis

class NodeBasis:
    def __init__(self, ns: NodeSet, U, t_hop=1.0):
        self.ns, self.U, self.t = ns, U, t_hop
        self.W, self.E = [], []                         # W_c: columns = basis states on the local bare index; E_c: node energies
        for c in ns.nodes:
            h = local_hamiltonian(c, ns.bonds, U, t_hop); W = block_eigenbasis(c, h)
            self.W.append(W); self.E.append(np.real(np.einsum("ij,ik,kj->j", W.conj(), h, W)))
            assert np.allclose(W.conj().T @ h @ W, np.diag(self.E[-1]), atol=1e-12)
        # parity per basis index (blocks keep the local particle number)
        self.par = [ns.parity[i][np.argmax(np.abs(W), axis=0)] for i, W in enumerate(self.W)]   # each column lives in one block
        self.terms = []                                 # sparse column tables of every hop term
        for a, b in ns.inter:
            for p, q in ((a, b), (b, a)):
                for spin in (0, 1):
                    ca, Ma, cb, Mb, between = ns.hop_factors(p, q, spin)
                    A = self.W[ca].conj().T @ Ma @ self.W[ca]; B = self.W[cb].conj().T @ Mb @ self.W[cb]
                    self.terms.append((ca, self._table(A), cb, self._table(B), np.array(between, int)))

    @staticmethod
    def _table(M, tol=1e-14):
        """Column l of M -> (rows[l, :k], vals[l, :k]) padded with zeros; k = max nonzeros per column."""
        nz = [np.flatnonzero(np.abs(M[:, l]) > tol) for l in range(M.shape[1])]; k = max(1, max(len(z) for z in nz))
        rows = np.zeros((M.shape[1], k), np.int64); vals = np.zeros((M.shape[1], k), complex)
        for l, z in enumerate(nz): rows[l, :len(z)] = z; vals[l, :len(z)] = M[z, l]
        return rows, vals

    def energy_diag(self, L):
        return sum(self.E[c][L[:, c]] for c in range(L.shape[1]))

def merge(keys, amps):
    """Sum duplicate keys (sorted output)."""
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=amps.real, minlength=u.size) + 1j * np.bincount(inv, weights=amps.imag, minlength=u.size)

def select(score, k):
    """Indices (ascending) of the k largest scores; ties at the cut go to the lowest positions, i.e. the lowest keys when the keys are
    sorted (they always are: merge / topk / product_state return sorted keys). Machine-independent, unlike argpartition's tie order.
    k None or <= 0 means no cap."""
    if k is None or k <= 0 or score.size <= k: return np.arange(score.size)
    th = np.partition(score, score.size - k)[score.size - k]
    above = np.flatnonzero(score > th); tie = np.flatnonzero(score == th)
    sel = np.concatenate([above, tie[:k - above.size]]); sel.sort(); return sel

def select_q(score, k, tie=None, digits=12):
    """select() with ties made implementation-independent (the rule of the CUDA engine's select_q): scores are quantized to `digits` significant
    digits relative to the maximum (rounding noise cannot split a tie), and ties at the cut are broken by ascending `tie` (a label both
    implementations can compute, e.g. the sector index); tie None = position. k None or <= 0 = no cap."""
    if k is None or k <= 0 or score.size <= k: return np.arange(score.size)
    mx = score.max(); qs = np.round(score / mx * 10.0 ** digits).astype(np.int64) if mx > 0 else np.zeros(score.size, np.int64)
    th = np.partition(qs, qs.size - k)[qs.size - k]; above = np.flatnonzero(qs > th); tied = np.flatnonzero(qs == th)
    if tie is not None: tied = tied[np.argsort(tie[tied], kind="stable")]
    sel = np.concatenate([above, tied[:k - above.size]]); sel.sort(); return sel

def topk(keys, amps, k):
    sel = select(np.abs(amps), k); return keys[sel], amps[sel]

def apply_V(nb: NodeBasis, keys, amps, chunk=20000):
    """V |psi> as a merged sparse vector."""
    ns = nb.ns; outk, outa = [], []
    for s in range(0, keys.size, chunk):
        k_, a_ = keys[s:s + chunk], amps[s:s + chunk]; L = ns.unpack(k_)
        for ca, (ra, va), cb, (rb, vb), between in nb.terms:
            la, lb = L[:, ca], L[:, cb]
            sign = np.ones(k_.size)
            for k in between: sign = sign * nb.par[k][L[:, k]]
            base = k_ & ~(((1 << ns.bits[ca]) - 1) << ns.shift[ca]) & ~(((1 << ns.bits[cb]) - 1) << ns.shift[cb])
            nk = (base[:, None, None] | (ra[la][:, :, None] << ns.shift[ca]) | (rb[lb][:, None, :] << ns.shift[cb]))
            na = (-nb.t) * (a_ * sign)[:, None, None] * va[la][:, :, None] * vb[lb][:, None, :]
            keep = na != 0; outk.append(nk[keep]); outa.append(na[keep])
    if not outk: return keys[:0], amps[:0]
    return merge(np.concatenate(outk), np.concatenate(outa))

def lookup(keys, ref_keys, ref_amps):
    """Amplitudes of the sorted sparse vector (ref_keys, ref_amps) on keys (0 where absent)."""
    j = np.searchsorted(ref_keys, keys); j = np.minimum(j, max(ref_keys.size - 1, 0))
    hit = (ref_keys.size > 0) & (ref_keys[j] == keys) if ref_keys.size else np.zeros(keys.size, bool)
    return np.where(hit, ref_amps[j] if ref_keys.size else 0, 0)

def bfam_select(keys, amps, m, chi, w):
    """Two-pass rule of the orbital engine ("family B", core/cpp/gpu/select_bfam.cuh): keep the m largest s = |v|^2/sum|v|^2 + w |v||chi|/sum|v||chi|."""
    if amps.size <= m: return keys, amps
    v = np.abs(amps); c = np.abs(lookup(keys, *chi)); v2 = v * v; vc = v * c
    sc = v2 / v2.sum() + (w * vc / vc.sum() if vc.sum() > 0 else 0)
    sel = select(sc, m); return keys[sel], amps[sel]

def step(nb: NodeBasis, keys, amps, dt, m, order=4, midcap=None, normalize=True, chi=None, w=0.0, return_cand=False):
    """One Strang step (dt < 0 gives the exact adjoint of the untruncated step). Truncation: amplitude top-m, or bfam_select
    when chi = (keys, amps) and w > 0. Returns (keys, amps, lost) with lost = 1 - |out|^2/|in|^2 before renormalization
    (all truncations of the step, midcap included); with return_cand also the sorted candidate keys before the final trim."""
    n_in = np.vdot(amps, amps).real
    L = nb.ns.unpack(keys); ph = np.exp(-0.5j * dt * nb.energy_diag(L)); amps = amps * ph
    tk, ta = keys, amps; allk, alla = [keys], [amps]
    for n in range(1, order + 1):
        tk, ta = apply_V(nb, tk, ta); ta = ta * (-1j * dt / n)
        tk, ta = topk(tk, ta, midcap); allk.append(tk); alla.append(ta)
    keys, amps = merge(np.concatenate(allk), np.concatenate(alla))
    L = nb.ns.unpack(keys); amps = amps * np.exp(-0.5j * dt * nb.energy_diag(L))
    cand = keys
    if chi is not None and w > 0 and m: keys, amps = bfam_select(keys, amps, m, chi, w)
    else: keys, amps = topk(keys, amps, m)
    n1 = np.vdot(amps, amps).real; out = (keys, (amps / np.sqrt(n1) if normalize else amps), 1.0 - n1 / n_in)
    return out + (cand,) if return_cand else out

def product_state(nb: NodeBasis, local_vectors, tol=1e-14):
    """Tensor product of node-local vectors (local bare index) -> sparse node-basis state."""
    ns = nb.ns; keys = np.zeros(1, np.int64); amps = np.ones(1, complex)
    for c, v in enumerate(local_vectors):
        w = nb.W[c].conj().T @ v; nz = np.flatnonzero(np.abs(w) > tol)
        keys = (keys[:, None] | (nz.astype(np.int64) << ns.shift[c])[None, :]).ravel(); amps = (amps[:, None] * w[nz][None, :]).ravel()
    o = np.argsort(keys); return keys[o], amps[o]
