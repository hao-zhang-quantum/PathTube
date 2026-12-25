#!/usr/bin/env python3
# Which worldlines to keep, chosen by measured importance: add or remove one worldline at a time, measure how much the value moves, and
# swap the unimportant kept ones for the important dropped ones. Pure numpy on stored screen tables; frontier.py iterates this rule and
# runs the screens. R32 below is the residence set of W = 32 on 65 qubits, B32 the set the rule makes from it (the base set of
# repro/65q_worldlines). The text below is also the usage message.
"""PathTube-Worldline (PathTube-WL): choose the kept worldlines of a rule-D truncation by measured importance.

Importance of a worldline w relative to a base kept set K is measured, not estimated: toggle w alone (forward screen: add a dropped w,
reverse screen: remove a kept w) and take
    d_w(k, s) = off(K with w toggled)(k, s) - off(K)(k, s),        rms_w = sqrt(mean over (k, s) of d_w^2),
over screening circuits k and gate-indexed sign samples s (GSIGN=1: the same gate gets the same sign in every configuration, so d_w is
the effect of w and not a fresh sign draw); off = C4(branch 0) - mean of the Pauli branches.
The rule (v1; it makes B32 from R32 at 65 qubits):
  1. forward screen: sort the dropped worldlines by rms_w, largest first; the cliff is the largest ratio rms_(i) / rms_(i+1) between
     neighbours; the n worldlines above it are added;
  2. reverse screen: the n removable kept worldlines (not the measurement or butterfly worldlines) with the smallest rms_w are
     removed, so W stays the same.
Guards (none changes B32, where every rms is >= 1.9e-4 and the cliff ratio is 4.16):
  - candidates with rms <= fl = max(FLOOR, FLOOR_REL * largest rms) are nulls (a direct state vector gives rounding-level d_w for
    flips that cannot act; FLOOR is the caller's noise estimate, default 0) and take no part in the ratios among the others;
  - the cliff is the largest ratio among the survivors if it reaches MIN_RATIO = 2; otherwise, if there are nulls and the smallest
    survivor is >= MIN_RATIO * fl, the boundary to the nulls is the cliff and every survivor is above it (one dominant worldline, or a
    few over rounding-level nulls); otherwise nothing is added. MIN_RATIO is a heuristic, not a significance test: for Gaussian noise
    in 33 candidates of 16 samples a ratio >= 2 has probability about 2e-4, for heavy-tailed noise much more, so give FLOOR as a
    multiple of the noise of rms when the screen is noisy;
  - added and removed are paired in order (most important added with least important removed) and a pair is swapped only if the
    removed rms is below the added rms;
  - the screens must cover exactly the dropped worldlines (forward) and the removable kept worldlines (reverse), with finite values.
Inputs are screen records: one 'label -> off per (k, s)' table per screen, with the label 'base' for K itself and 'wl<w>' for the
toggles. read_flip21() reads flip21.py run output (vals.jsonl, off_per_sample), read_waist() reads tw_dist_k.py output (values_U.tsv).
usage:
  python select_kept.py configs N K MUST [ADD|all]    print the screen configurations 'label W kept' (forward and reverse), N qubits
  python select_kept.py select FIXTURE.json           apply the v1 rule to a stored pair of screens (keys n K must forward reverse)
"""
import sys, os, json, glob, numpy as np
FLOOR_REL, MIN_RATIO = 1e-3, 2.0


def parse_set(s):
    return sorted({int(x) for x in s.split(",") if x.strip()})


def screen_configs(K, must, n, add=None):
    """forward: K + {j} for every dropped j (or the given candidates); reverse: K - {i} for every kept i not in must"""
    K = sorted(set(K)); must = set(must); assert must <= set(K), "the base kept set must contain the measurement and butterfly worldlines"
    add = [j for j in range(n) if j not in K] if add is None else sorted(set(add) - set(K))
    fw = [("base", len(K), K)] + [(f"wl{j}", len(K) + 1, sorted(K + [j])) for j in add]
    rv = [("base", len(K), K)] + [(f"wl{i}", len(K) - 1, [w for w in K if w != i]) for i in K if i not in must]
    return fw, rv


def importance(table):
    """table: label -> array of off per (k, s), 'base' included -> {worldline: rms of d_w}"""
    assert "base" in table, "screen without its base"; b = np.asarray(table["base"], float); assert np.all(np.isfinite(b)), "base: non-finite off"
    out = {}
    for lab, v in table.items():
        if lab == "base": continue
        v = np.asarray(v, float); assert v.shape == b.shape, (lab, v.shape, b.shape); assert np.all(np.isfinite(v)), f"{lab}: non-finite off"
        out[int(lab[2:])] = float(np.sqrt(((v - b) ** 2).mean()))
    return out


def cliff(rms, floor=0.0):
    """-> (worldlines above the cliff, its ratio, the next largest ratio among the survivors, the nulls, where the cliff is: 'survivors',
    'nulls' or 'none'); see the module docstring; ties in rms broken by worldline index"""
    top = max(rms.values()) if rms else 0.0; fl = max(floor, FLOOR_REL * top)
    r = sorted((w for w in rms if rms[w] > fl), key=lambda w: (-rms[w], w)); nulls = sorted(w for w in rms if rms[w] <= fl)
    v = np.array([rms[w] for w in r]); q = v[:-1] / v[1:] if len(r) > 1 else np.array([])
    i = int(np.argmax(q)) if len(q) else -1; q2 = float(np.sort(q)[-2]) if len(q) > 1 else float("nan")
    if i >= 0 and q[i] >= MIN_RATIO: return r[:i + 1], float(q[i]), q2, nulls, "survivors"
    if r and nulls and fl > 0 and v[-1] >= MIN_RATIO * fl: return r, float(v[-1] / fl), float(q[i]) if i >= 0 else float("nan"), nulls, "nulls"
    return [], float(q[i]) if i >= 0 else float("nan"), q2, nulls, "none"


def select_v1(K, fw_table, rv_table, must, n, floor=0.0, cand=None):
    """the v1 rule: add the worldlines above the forward cliff, remove as many of the least important removable kept worldlines (each
    pair swapped only if it gains); the screens must cover the forward candidates (cand, default range(n) - K) and K - must (reverse)
    exactly"""
    K = sorted(set(K)); must = set(must); assert must <= set(K), "the base kept set must contain the measurement and butterfly worldlines"
    rf, rr = importance(fw_table), importance(rv_table); cand = set(range(n)) - set(K) if cand is None else set(cand)
    assert cand.isdisjoint(K) and max(cand | set(K)) < n, "forward candidates must be dropped worldlines below n"
    assert set(rf) == cand, f"forward screen covers {sorted(set(rf) ^ cand)} wrongly"
    assert set(rr) == set(K) - must, f"reverse screen covers {sorted(set(rr) ^ (set(K) - must))} wrongly"
    up, q, q2, nulls, where = cliff(rf, floor); down = sorted(rr, key=lambda w: (rr[w], w))
    pairs = [(a, b) for a, b in zip(up, down) if rr[b] < rf[a]]; added = [a for a, _ in pairs]; removed = sorted(b for _, b in pairs)
    new = sorted((set(K) | set(added)) - set(removed)); assert len(new) == len(K)
    return dict(kept=new, added=added, removed=removed, above_cliff=up, cliff_ratio=q, second_ratio=q2, nulls=nulls, cliff_at=where,
                rms_added=[rf[w] for w in added], rms_removed=[rr[w] for w in removed],
                largest_removed=max((rr[w] for w in removed), default=float("nan")), smallest_added=min((rf[w] for w in added), default=float("nan")))


def read_flip21(d, name=lambda x: x):
    """flip21.py run output: d/<dir>/vals.jsonl -> label name(dir) (None: skipped) -> off per (k, s), k major and seed minor; every
    label must have the same circuits and seeds"""
    T, meta = {}, None
    for p in sorted(glob.glob(os.path.join(d, "*", "vals.jsonl"))):
        lab = name(os.path.basename(os.path.dirname(p))); recs = {}
        if lab is None: continue
        assert lab not in T, f"{p}: label {lab} twice"
        for l in open(p):
            r = json.loads(l); assert r["k"] not in recs, f"{p}: circuit {r['k']} twice (rerun appended)"; recs[r["k"]] = r
        assert recs, f"{p}: empty"; m = (sorted(recs), recs[min(recs)]["S"], recs[min(recs)]["seed0"])
        assert meta is None or m == meta, f"{p}: circuits/seeds {m} differ from {meta}"; meta = m
        T[lab] = np.concatenate([recs[k]["off_per_sample"] for k in sorted(recs)])
    return T


def read_waist(d, ks, seeds, nbr, name=lambda x: x):
    """tw_dist_k.py output: d/<dir>/n*/values_U.tsv -> label name(dir) (None: skipped) -> off per (k, s); branch 0 minus the mean of
    branches 1..nbr-1"""
    T = {}
    for o in sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)):
        V = {}; lab = name(os.path.basename(o))
        if lab is None: continue
        for p in glob.glob(os.path.join(o, "n*", "values_U.tsv")):
            for l in open(p):
                if l.startswith("#") or not l.strip(): continue
                c = l.split("\t"); key = (int(c[2]), int(c[3]), int(c[4])); assert key not in V, f"{p}: {key} twice"; V[key] = float(c[7])
        assert V, f"{o}: no values (an incomplete screen configuration)"; assert lab not in T, f"{o}: label {lab} twice"
        T[lab] = np.array([V[(k, s, 0)] - np.mean([V[(k, s, b)] for b in range(1, nbr)]) for k in ks for s in seeds])
    return T


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "configs":
        n, K, must = int(sys.argv[2]), parse_set(sys.argv[3]), parse_set(sys.argv[4]); assert max(K) < n, "kept worldline >= N"
        add = None if len(sys.argv) < 6 or sys.argv[5] == "all" else parse_set(sys.argv[5])
        fw, rv = screen_configs(K, must, n, add)
        for tag, cf in (("fw", fw), ("rv", rv)):
            for lab, W, k in cf: print(f"{tag}\t{lab}\t{W}\t{','.join(map(str, k))}")
    elif mode == "select":
        F = json.load(open(sys.argv[2])); r = select_v1(F["K"], F["forward"], F["reverse"], F["must"], F["n"], F.get("floor", 0.0), F.get("cand"))
        print(f"added {r['added']} (cliff at the {r['cliff_at']}, ratio {r['cliff_ratio']:.2f}, next largest {r['second_ratio']:.2f}; smallest added rms {r['smallest_added']:.4f})")
        if r["above_cliff"] != r["added"]: print(f"above the cliff {r['above_cliff']}: the rest did not pair with a less important kept worldline")
        print(f"removed {r['removed']} (largest removed rms {r['largest_removed']:.4f}); nulls below the floor: {r['nulls'] or 'none'}")
        print(f"kept W {len(r['kept'])}: {','.join(map(str, r['kept']))}")
    else: sys.exit(__doc__)
