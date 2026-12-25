"""Exact sampling of bare (site-occupation) configurations from a sparse node-basis state, node by node (used by mp/tools/measure5x5.py).
For node c the marginal over the not-yet-sampled nodes needs no basis change of those nodes (their node bases are unitary, so summing
|.|^2 over their bare labels equals summing over their basis labels): p(b_c | prefix) = sum_rest |(W_c y(., rest))[b_c]|^2 / Z, where y is
the conditional state given the prefix. Samples are drawn as a tree: all samples sharing a prefix share one conditional state, so the
cost is (number of distinct prefixes) x (size of their conditional states), not samples x state size.
sample(eng, keys, amps, S, rng) needs an mp2_engine.MPEngine whose W holds the node bases of the state; it returns an (S, n_nodes) array
of local bare indices per node (node-contiguous labels: bit 2k = up, bit 2k+1 = down electron on site k of the node)."""
import numpy as np

def _node_transform(eng, c, keys, amps):
    """Rotate node c of the sparse state from its basis labels to local bare labels (other nodes untouched); returns
    (bare label of node c, key with node c cleared, amplitude), not merged across different bare labels."""
    ns = eng.ns; L = ns.unpack(keys); lc = L[:, c]; d = 4 ** len(ns.nodes[c])
    Wfull = np.zeros((d, d), complex)
    for q, idx in eng.blocks[c].items(): Wfull[np.ix_(idx, idx)] = eng.W[c][q]
    rows, vals = eng.table(Wfull)                                 # column l (basis label) -> bare labels b with W[b, l]
    rest = keys & ~(((1 << ns.bits[c]) - 1) << ns.shift[c])
    b = rows[lc]; v = amps[:, None] * vals[lc]; m = v != 0
    return b[m], np.broadcast_to(rest[:, None], b.shape)[m], v[m]

def sample(eng, keys, amps, S, rng):
    """S exact samples from |psi|^2 of the sparse state (keys, amps) in eng's node bases."""
    ns = eng.ns; nn = len(ns.nodes); out = np.zeros((S, nn), np.int64)
    stack = [(np.arange(S), keys, amps)]                          # (sample ids, conditional state)
    for c in range(nn):
        nxt = []
        for ids, k, a in stack:
            b, rest, v = _node_transform(eng, c, k, a)
            # y(b, rest) summed over the basis labels of node c
            key2 = rest | (b << ns.shift[c]); u, inv = np.unique(key2, return_inverse=True)
            y = np.bincount(inv, weights=v.real, minlength=u.size) + 1j * np.bincount(inv, weights=v.imag, minlength=u.size)
            bu = (u >> ns.shift[c]) & ((1 << ns.bits[c]) - 1); pb = np.bincount(bu, weights=np.abs(y) ** 2, minlength=4 ** len(ns.nodes[c]))
            pb = pb / pb.sum(); draws = rng.choice(pb.size, size=ids.size, p=pb); out[ids, c] = draws
            for bval in np.unique(draws):
                sel = bu == bval; nxt.append((ids[draws == bval], u[sel] & ~(((1 << ns.bits[c]) - 1) << ns.shift[c]), y[sel]))
        stack = nxt
    return out
