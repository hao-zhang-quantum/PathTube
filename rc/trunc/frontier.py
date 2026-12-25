#!/usr/bin/env python3
# Small kept sets from the top down: start from a large kept set, drop the two least important worldlines, repair the set with the
# rule of select_kept.py, repeat. Also here: the choice of a kept set per circuit, the first-order cluster correction and the average of the
# common and per-circuit families. The text below is also the usage message.
"""PathTube-Worldline: the frontier rule (kept sets from the top down) and the two-family value.

Start from a large connected kept set. To go from W to W - DROP, remove the DROP removable kept worldlines (not the measurement or
butterfly worldlines) with the smallest reverse-screen rms on the current set, then iterate the v1 rule (select_kept.select_v1) on the
new set: screen it (forward: add each dropped worldline; reverse: remove each removable kept one), swap, and screen again, until the set
does not change, a proposed set has already been a base (a cycle: stop on the current, screened set), or MAXR screens. The last screen
is on the final set, so its reverse table gives the next step's removal and its forward table ranks the correction's toggles.
Screens: circuits 0-7, gate-indexed sign seeds 1000, 1001, direct state vector, off = C4(branch 0) - mean of the Pauli branches.

connected(C, K): with kept set K the off-diagonal OTOC is exactly zero unless the measurement worldline reaches a butterfly worldline
through gates whose two worldlines are both kept (ignoring time order, so this is the necessary condition); a disconnected start set
gives an all-zero screen and the rule cannot start (at 65 qubits the residence sets of W18 to W22 are disconnected).

The last step on the final set is the first-order cluster correction (no free parameters): with F_0 the rule-D
value and F_j the value with dropped worldline j added (same gate-indexed signs), S = sum_j mean_s (F_j - F_0); the amplitude part g F_0
(slope of S on F_0 over the circuits) is removed, the rest (the shape, centred) is added with weight w = its split-half reliability
(samples split in two halves, Spearman-Brown, clipped to [0, 1]): corrected = F_0 + w shape. Production runs it with wl21.py run CCE=1.
The two-family value: the corrected values of two kept-set families are averaged per circuit. Family 1 is the common set
(the chain's final set at W, chosen on circuits 0-7). Family 2 gives circuit k its own set: the same v1 iteration (iterate) started from
the common set, on screens of circuit k alone with NSC gate-indexed sign seeds 1000.. (8 at 40q).
Each family gets the cluster correction over the 50 circuits with its own toggles (at 40q every dropped worldline; at 65q the
16 ranked first by the family's own last forward screen on the final set, which select writes as 'toggles'), and the value is the
arithmetic mean of the two corrected values, no weights. The two families err on different circuits (residual correlation 0.18 to 0.52
at 40q W22 to W26), members of one family do not (0.56 to 0.81), so a third member of either family adds little.
Selection reads only the circuit's own truncated quantities; no device and no exact values.
Library: connected, shrink, step, cluster_correction, average_families, load_cce (pure logic, CPU); iterate, chain (drive a screener);
         Screener (in-process screens on one GPU, small circuits, gates; per-circuit selection).
CLI:     python frontier.py connected n W k0 k1        residence set of W on circuits k0..k1-1: connected or not
         python frontier.py chain n W0 W1 [NC]        in-process chain from the residence set of W0 down to W1 (GPU; small n)
         python frontier.py select n k KEPT NSC OUT   per-circuit selection for circuit k from the common set KEPT (comma list),
                                                      NSC screen seeds (GPU; env NP required: 4 at 40q, 2 at 65q; DT default c64); writes
                                                      OUT/pc.json (final_set, toggles = the 16 dropped ranked first by the last forward
                                                      screen) and prints SELECT ... kept <final set> toggles <list>; produce it with
                                                      wl21.py run CCE=1 KEPT=<final> on k (40q: every dropped toggled; 65q: CCEJ=<toggles>)
         python frontier.py value n W COMMON PERCIRCUIT [NC]   the two-family value from wl21 CCE=1 records (files or directories):
                                                      a header line (w and g of each family; the shared S, seed0, NP, dt, toggle count
                                                      and all_toggled once; refuses families that differ in any of these, and a common
                                                      family with more than one kept set or toggle list), then one JSON line per
                                                      circuit (common, per-circuit, value)
"""
import os, sys, json, numpy as np
import select_kept as sk
DROP, MAXR = 2, 6


def connected(C, K):
    from wl21 import worldlines
    trace, at = worldlines(C); K = set(K); adj = {w: set() for w in K}
    if C["qm"] not in K: return False
    for row, m in zip(trace, C["moments"]):
        for w, o in zip(row, m):
            if o[0] == "2q" and w[0] in K and w[1] in K: adj[w[0]].add(w[1]); adj[w[1]].add(w[0])
    seen, todo = {C["qm"]}, [C["qm"]]
    while todo:
        x = todo.pop()
        for y in adj[x]:
            if y not in seen: seen.add(y); todo.append(y)
    return any(at["L"][q] in seen for q in C["bf"])


def must_of(C):
    from wl21 import worldlines
    _, at = worldlines(C); return sorted({C["qm"]} | {at["L"][q] for q in C["bf"]})


def shrink(K, rv_table, must, drop=DROP):
    """-> (K minus the drop removable worldlines of smallest reverse rms, the removed ones); rv_table covers exactly K - must"""
    rr = sk.importance(rv_table); assert set(rr) == set(K) - set(must), "reverse screen does not cover the removable kept worldlines"
    out = sorted(rr, key=lambda w: (rr[w], w))[:drop]; assert len(out) == drop, ("fewer removable worldlines than drop", len(rr), drop)
    return sorted(w for w in K if w not in out), out


def step(K, fw_table, rv_table, must, n, bases):
    """one iteration of the v1 rule on K -> (next set or None if the iteration ends, why: 'moved' / 'converged' / 'cycle', v1 result)"""
    r = sk.select_v1(K, fw_table, rv_table, must, n); new = r["kept"]
    if new == sorted(K): return None, "converged", r
    if any(new == sorted(b) for b in bases): return None, "cycle", r
    return new, "moved", r


def top_toggles(fw_table, m=16):
    rf = sk.importance(fw_table); return sorted(rf, key=lambda j: (-rf[j], j))[:m]


def _shape(F0, dj):
    S = dj.sum(1); g = np.polyfit(F0, S, 1)[0]; sh = S - g * F0; return sh - sh.mean(), g


def cluster_correction(o0, oj):
    """o0 (circuits, samples) rule-D off per sample, oj (circuits, samples, toggles) off with each toggle added
    -> dict(value = F_0 + w shape per circuit, F0, g, w), w = split-half reliability of the shape in [0, 1]"""
    o0, oj = np.asarray(o0, float), np.asarray(oj, float); d = oj - o0[:, :, None]; F0 = o0.mean(1); sh, g = _shape(F0, d.mean(1)); h = o0.shape[1] // 2
    sa, _ = _shape(o0[:, :h].mean(1), d[:, :h].mean(1)); sb, _ = _shape(o0[:, h:].mean(1), d[:, h:].mean(1)); r = np.corrcoef(sa, sb)[0, 1]
    w = float(np.clip(2 * r / (1 + r), 0, 1)); return dict(value=F0 + w * sh, F0=F0, g=float(g), w=w)


def average_families(*ccs):
    """the two-family value. ccs = cluster_correction results of the same circuits on kept sets from different selection
    families (the common set of the chain; the per-circuit sets): the arithmetic mean of their corrected values per circuit, no weights"""
    v = [np.asarray(c["value"], float) for c in ccs]; assert len(v) >= 2 and all(x.shape == v[0].shape for x in v); return np.mean(v, axis=0)


def load_cce(path, n, W, ks=range(50), meta=False):
    """wl21.py run CCE=1 records (vals.jsonl files; a directory is searched recursively) -> (off0 (circuits, samples), offj (circuits,
    samples, toggles), kept sets[, meta]) for circuits ks; refuses duplicates, missing circuits, other n or W, and a family whose records
    differ in S, seed0, NP, dt or toggle count. meta = dict(S, seed0, NP, dt, toggles = count, all_toggled = every dropped toggled)"""
    import glob
    fs = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "vals.jsonl"), recursive=True)); R = {}
    for f in fs:
        for l in open(f):
            r = json.loads(l); assert r["n"] == n and r["W"] == W and r["rule"] == "D-CCE1", (f, r["n"], r["W"], r["rule"]); assert r["k"] not in R, (f, r["k"]); R[r["k"]] = r
    assert set(ks) <= set(R), ("missing circuits", sorted(set(ks) - set(R)))
    M = {(R[k]["S"], R[k]["seed0"], R[k]["NP"], R[k]["dt"], len(R[k]["dropped"]), set(R[k]["dropped"]) == set(R[k]["all_dropped"])) for k in ks}
    assert len(M) == 1, ("records of one family differ in S, seed0, NP, dt or toggles", sorted(M, key=str)); m = M.pop()
    o0 = np.array([R[k]["off0_per_sample"] for k in ks]); oj = np.array([R[k]["offj_per_sample"] for k in ks]); assert oj.ndim == 3 and oj.shape[:2] == o0.shape
    out = (o0, oj, [R[k]["kept_set"] for k in ks])
    return out + (dict(zip(("S", "seed0", "NP", "dt", "toggles", "all_toggled"), m), dropped=[sorted(R[k]["dropped"]) for k in ks]),) if meta else out


class Screener:
    """screens on one GPU in process: off per (circuit, seed) for rule D with gate-indexed signs (wl21.Trunc, c4_wl), NP Pauli pairs"""
    def __init__(self, n, circuits, seeds, NP=2, gpu="0", dt="c128"):
        from google_circ import load
        from trunc21 import GPUSim, pauli_pairs
        self.n, self.ks, self.seeds = n, list(circuits), list(seeds); self.C = {k: load(n, k) for k in self.ks}
        self.pp = {k: pauli_pairs(n, k, NP) for k in self.ks}; self.sim = GPUSim(gpu, dt)
    def off(self, K):
        from wl21 import Trunc, c4_wl
        v = []
        for k in self.ks:
            for s in self.seeds:
                T = Trunc(self.C[k], len(K), s, K=sorted(K), gsign=True); self.sim.cache.clear()
                c = [c4_wl(self.sim, T)] + [c4_wl(self.sim, T, P1, P2) for P1, P2 in self.pp[k]]; v.append(c[0] - float(np.mean(c[1:])))
        return v
    def screens(self, K, must):
        base = self.off(K); fw = {"base": base}; rv = {"base": base}
        for j in sorted(set(range(self.n)) - set(K)): fw[f"wl{j}"] = self.off(sorted(K + [j]))
        for i in K:
            if i not in must: rv[f"wl{i}"] = self.off([w for w in K if w != i])
        return fw, rv


def iterate(scr, K, must, n, log=None):
    """the v1 iteration on K until the set does not change, a proposed set was already a base (cycle: stop on the current, screened set),
    or MAXR screens -> (final set, why: converged / cycle / maxr, screens used, last forward and reverse tables, per-screen record). The
    last screen is always on the final set. Shared by chain (each step of the top-down chain) and the per-circuit selection (CLI select)"""
    K = sorted(K); bases = [K]; why = "moved"; rec = []
    while why == "moved" and len(rec) < MAXR:
        fw, rv = scr.screens(K, must); new, why, r = step(K, fw, rv, must, n, bases)
        rec.append(dict(set=K, base=[float(x) for x in fw["base"]], fw=sk.importance(fw), rv=sk.importance(rv), added=r["added"],
                        removed=r["removed"], why=why, cliff_at=r["cliff_at"], cliff_ratio=r["cliff_ratio"]))
        if log: log(f"W{len(K)} round {len(rec)}: +{r['added']} -{r['removed']} ({why})")
        if why == "moved":
            if len(rec) >= MAXR: why = "maxr"; rec[-1]["why"] = why; break
            K = new; bases.append(K)
    return K, why, len(rec), fw, rv, rec


def chain(scr, start, W1, must, log=print, m=16):
    """in-process top-down chain from the set start down to W1 -> list of (W, final set, why, rounds, the m correction toggles ranked by
    the last forward screen on that set)"""
    fw, rv = scr.screens(start, must); K = sorted(start); out = [(len(K), K, "start", 0, top_toggles(fw, m))]
    while len(K) - DROP >= W1:
        K, gone = shrink(K, rv, must); log(f"W{len(K)}: start = minus {gone}")
        K, why, rounds, fw, rv, _ = iterate(scr, K, must, scr.n, log)
        out.append((len(K), K, why, rounds, top_toggles(fw, m)))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    from google_circ import load
    from wl21 import Trunc
    if mode == "connected":
        n, W, k0, k1 = (int(x) for x in sys.argv[2:6])
        for k in range(k0, k1): C = load(n, k); print(f"{n}q W{W} k{k}: residence set connected {connected(C, Trunc(C, W, 0).K)}")
    elif mode == "chain":
        n, W0, W1 = (int(x) for x in sys.argv[2:5]); NC = int(sys.argv[5]) if len(sys.argv) > 5 else 8
        C0 = load(n, 0); must = must_of(C0); start = sorted(Trunc(C0, W0, 0).K)
        scr = Screener(n, range(NC), (1000, 1001), int(os.environ.get("NP", 2)), os.environ.get("GPU", "0"), os.environ.get("DT", "c128"))
        for W, K, why, rounds, _ in chain(scr, start, W1, must): print(f"CHAIN {n}q W{W}: {why} after {rounds} screens; kept {','.join(map(str, K))}", flush=True)
        print("@@CHAIN_DONE@@", flush=True)
    elif mode == "select":
        n, k = int(sys.argv[2]), int(sys.argv[3]); K0 = sorted(int(x) for x in sys.argv[4].split(",")); nsc, out = int(sys.argv[5]), sys.argv[6]
        assert "NP" in os.environ, "set NP (Pauli pairs of the screens: 4 at 40q, 2 at 65q, as in production)"
        C = load(n, k); must = must_of(C); W = len(K0); NP, dt = int(os.environ["NP"]), os.environ.get("DT", "c64")
        assert len(set(K0)) == W and 0 <= min(K0) and max(K0) < n and set(must) <= set(K0) and nsc > 0, "KEPT: distinct worldlines in 0..n-1 holding the must set; NSC > 0"
        assert connected(C, K0), "the common set is not connected on this circuit"
        scr = Screener(n, [k], range(1000, 1000 + nsc), NP, os.environ.get("GPU", "0"), dt); K, why, rounds, fw, _, rec = iterate(scr, K0, must, n)
        os.makedirs(out, exist_ok=True); J = top_toggles(fw, 16)
        json.dump(dict(n=n, W=W, k=k, start_set=K0, final_set=K, why=why, screens=rounds, toggles=J, screen_seeds=list(scr.seeds), NP=NP, dt=dt, rounds=rec),
                  open(os.path.join(out, "pc.json"), "w"))
        print(f"SELECT {n}q W{W} k{k}: {why} after {rounds} screens; in {sorted(set(K) - set(K0))} out {sorted(set(K0) - set(K))}; kept {','.join(map(str, K))}"
              f" toggles {','.join(map(str, J))}", flush=True)
    elif mode == "value":
        n, W = int(sys.argv[2]), int(sys.argv[3]); NC = int(sys.argv[6]) if len(sys.argv) > 6 else 50
        (a0, aj, Ka, ma), (b0, bj, Kb, mb) = (load_cce(p, n, W, range(NC), meta=True) for p in sys.argv[4:6]); ca, cb = cluster_correction(a0, aj), cluster_correction(b0, bj)
        F6 = ("S", "seed0", "NP", "dt", "toggles", "all_toggled")
        assert all(ma[f] == mb[f] for f in F6), ("the two families differ", {f: (ma[f], mb[f]) for f in F6}); v = average_families(ca, cb)
        assert len({tuple(K) for K in Ka}) == 1 and len({tuple(d) for d in ma["dropped"]}) == 1, "the common family must use one kept set and one toggle list for every circuit"
        print(json.dumps(dict(n=n, W=W, families=["common", "per-circuit"], w=[ca["w"], cb["w"]], g=[ca["g"], cb["g"]], same_set=sum(x == y for x, y in zip(Ka, Kb)), **{f: ma[f] for f in F6})))
        for k in range(NC): print(json.dumps(dict(k=k, common=float(ca["value"][k]), per_circuit=float(cb["value"][k]), value=float(v[k]))))
    else: sys.exit(__doc__)
