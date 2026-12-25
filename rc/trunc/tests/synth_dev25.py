"""Synthetic screener (no circuit, no GPU) for the CPU gate F8 of the per-circuit selection (test_dev25.py): it has the interface of
frontier.Screener and returns made-up off values, so that frontier.iterate and frontier.chain can be tested on their logic alone.
off(K)(seed) = -(0.01 + sum of single weights over K) + sum of pair weights over pairs in K + a deterministic seed term; the pair
weights make the importance of a worldline depend on the rest of the set, so the iteration moves, converges, cycles or hits MAXR."""
import numpy as np


class SynthScreener:
    def __init__(self, n, seeds, case):
        g = np.random.default_rng([25, case]); self.n, self.ks, self.seeds = n, [0], list(seeds)
        self.a = g.exponential(1e-3, n); self.b = np.triu(g.normal(0, 4e-4, (n, n)), 1); self.e = g.normal(0, 1, (n, len(self.seeds)))
    def off(self, K):
        K = sorted(K); a = self.a[K].sum(); b = self.b[np.ix_(K, K)].sum()
        return [float(-(0.01 + a) + b + 2e-5 * self.e[K, i].sum() / np.sqrt(len(K))) for i in range(len(self.seeds))]
    def screens(self, K, must):
        base = self.off(K); fw = {"base": base}; rv = {"base": base}
        for j in sorted(set(range(self.n)) - set(K)): fw[f"wl{j}"] = self.off(sorted(K + [j]))
        for i in K:
            if i not in must: rv[f"wl{i}"] = self.off([w for w in K if w != i])
        return fw, rv
