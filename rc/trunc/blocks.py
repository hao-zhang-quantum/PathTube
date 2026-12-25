"""Block linked-cluster value of a truncated circuit: corrects the rule-D value for the dropped worldlines, block by block (pure numpy; the
commands that plan, run and combine the needed configurations are in blocks_run.py).

Rule D keeps the worldlines K quantum and freezes the dropped ones D into classical +-1 fields (gate-indexed signs, so every
configuration below sees the same frozen field on the same gate for a given sample). The dropped worldlines are split into blocks
b (tile: balanced sizes of at most m, few two-qubit gates between different blocks). With F0 = rule D on K and F_b = rule D on
K + b over the same samples, the circuit value is estimated by the linked-cluster expansion of log F over the blocks:

  first order   V1 = F0 * prod_b (F_b / F0)
  second order  V2 = V1 * prod_(b,c) F_bc F0 / (F_b F_c)          F_bc = rule D on K + b + c, over the chosen block pairs
                (the four F of a factor over the same samples: those of the pair runs, F0p and Fbp when they are fewer than the first order's)

Independent blocks multiply the value (log F is additive over them), which is why the expansion is made on log F: the additive sum
F0 + sum_b (F_b - F0) misses the products of block effects. On a circuit where some first-order ratio F_b / F0 is <= 0 the logarithm
does not exist and the value is the additive sum there (counted in fallback_first), and no second-order factor is applied on that circuit;
on the other circuits, where some second-order factor is <= 0, the value is V1 (counted in fallback_second). The two counts are disjoint.
All F are per-circuit means over samples of the same seeds.

The tiling is a local search (64 seeded starts, single swaps), not a proven minimum, and its result depends on the order of the
worldlines passed in; blocks_run.py passes them sorted.

Accuracy on the 50 circuits of 40 qubits (correlation with the exact values): first order from base sets of W = 26 / 24 / 22 / 20 / 18 gives
0.997 / 0.992 / 0.980 / 0.945 / 0.866; the error grows with the number of cut edges (dropped worldline pairs in different blocks joined by a
two-qubit gate). Second order over the linked pairs (block pairs joined by a cut edge) gives 0.969 / 0.987 from W = 18 / 20.
These numbers are recomputed from stored runs by the gate tests/test_dev26.py (F10c, F10i)."""
import itertools
import numpy as np


def links(A, tog):
    """{(a, b): gates} for the pairs of worldlines in tog joined by two-qubit gates; A = wl21.worldline_links(C, trace)"""
    t = sorted(int(x) for x in tog); return {(a, b): int(A[a, b]) for a, b in itertools.combinations(t, 2) if A[a, b] > 0}


def sizes(nd, m=4):
    """balanced block sizes for nd dropped worldlines, at most m per block"""
    assert nd >= 1 and m >= 1; k = -(-nd // m); return [nd // k + (i < nd % k) for i in range(k)]


def cut(L, blocks):
    """two-qubit gates between worldlines of different blocks"""
    return sum(v for (a, b), v in L.items() if not any(a in x and b in x for x in blocks))


def tile(tog, L, m=4, seed=28, starts=64, cost=None):
    """blocks of tog with few cut gates (a local search, not a proven minimum): from `starts` seeded random balanced splits, first-improvement single swaps between
    two blocks until none lowers the cost; the best (cost, sorted blocks) over the starts. The permutation is drawn from tog in the
    order given, so the order of tog matters; pass sorted(dropped). Returns (cost, blocks as sorted lists, sorted by first element)."""
    tog = [int(x) for x in tog]; assert len(set(tog)) == len(tog) and tog, "toggles must be distinct and nonempty"
    cost = cost or (lambda B: cut(L, B)); g = np.random.default_rng(seed); best = None
    for _ in range(starts):
        p = list(g.permutation(tog)); blocks = []; i = 0
        for s in sizes(len(tog), m): blocks.append(set(int(x) for x in p[i:i + s])); i += s
        c = cost(blocks); improved = True
        while improved:
            improved = False
            for a, b in itertools.combinations(range(len(blocks)), 2):
                for x in sorted(blocks[a]):
                    for y in sorted(blocks[b]):
                        blocks[a].remove(x); blocks[b].remove(y); blocks[a].add(y); blocks[b].add(x); c2 = cost(blocks)
                        if c2 < c: c = c2; improved = True; break
                        blocks[a].remove(y); blocks[b].remove(x); blocks[a].add(x); blocks[b].add(y)
                    if improved: break
                if improved: break
        key = (c, sorted(sorted(b) for b in blocks))
        if best is None or key < best: best = key
    return best[0], [sorted(b) for b in sorted(best[1])]


def cut_edges(L, blocks):
    """the worldline pairs (a, b) in different blocks joined by at least one two-qubit gate, sorted"""
    bid = {j: i for i, b in enumerate(blocks) for j in b}; return sorted(e for e in L if bid[e[0]] != bid[e[1]])


def linked_pairs(L, blocks):
    """block index pairs (i, j), i < j, joined by at least one cut edge, sorted"""
    bid = {j: i for i, b in enumerate(blocks) for j in b}; return sorted({tuple(sorted((bid[a], bid[b]))) for a, b in cut_edges(L, blocks)})


def value(F0, Fb, pairs=(), Fbc=None, F0p=None, Fbp=None):
    """linked-cluster value per circuit. F0 (ncirc,), Fb (ncirc, nblocks); pairs = [(i, j), ...] block index pairs with Fbc
    (ncirc, npairs) = rule D on K + block i + block j. Returns dict(value, first, additive, fallback_first, fallback_second):
    fallback_first counts circuits with some F_b / F0 <= 0 (value = additive, no second order there); fallback_second counts the
    other circuits with some second-order factor <= 0 (value = first order there). F0p (ncirc,), Fbp (ncirc, nblocks): the means of F0
    and F_b over the samples Fbc was run on, when the first order uses more samples than the pair runs (for example first order
    on 8, second-order factors F_bc F0p / (Fbp_b Fbp_c) on the first 4 of the same seeds); default F0, Fb (all on the same samples)."""
    F0 = np.asarray(F0, float); Fb = np.asarray(Fb, float)
    assert F0.ndim == 1 and Fb.ndim == 2 and Fb.shape[0] == F0.shape[0] and Fb.shape[1] >= 1, "F0 (ncirc,) and Fb (ncirc, nblocks)"
    assert np.all(np.isfinite(F0)) and np.all(np.isfinite(Fb)) and np.all(F0 != 0), "finite values and nonzero F0"
    r = Fb / F0[:, None]; bad1 = (r <= 0).any(1); add = F0 + (Fb - F0[:, None]).sum(1); V1 = np.where(bad1, add, F0 * r.prod(1))
    out = dict(first=V1, additive=add, fallback_first=int(bad1.sum()), fallback_second=0, value=V1)
    pairs = [tuple(int(x) for x in p) for p in pairs]
    if pairs:
        assert Fbc is not None, "second order needs Fbc"; Fbc = np.asarray(Fbc, float)
        assert Fbc.shape == (F0.shape[0], len(pairs)) and np.all(np.isfinite(Fbc)), "Fbc (ncirc, npairs)"
        assert len(set(pairs)) == len(pairs) and all(0 <= i < j < Fb.shape[1] for i, j in pairs), "distinct pairs i < j of block indices"
        F0p = F0 if F0p is None else np.asarray(F0p, float); Fbp = Fb if Fbp is None else np.asarray(Fbp, float)
        assert F0p.shape == F0.shape and Fbp.shape == Fb.shape and np.all(np.isfinite(F0p)) and np.all(np.isfinite(Fbp)), "F0p (ncirc,), Fbp (ncirc, nblocks)"
        used = sorted({b for p in pairs for b in p}); assert np.all(F0p != 0) and np.all(Fbp[:, used] != 0), "nonzero F0p and F_b of the paired blocks"
        f = np.stack([Fbc[:, q] * F0p / (Fbp[:, i] * Fbp[:, j]) for q, (i, j) in enumerate(pairs)], 1)
        bad2 = bad1 | (f <= 0).any(1); out.update(value=np.where(bad2, V1, V1 * f.prod(1)), fallback_second=int((bad2 & ~bad1).sum()))
    else:
        assert Fbc is None and F0p is None and Fbp is None, "Fbc, F0p or Fbp given without pairs"
    return out
