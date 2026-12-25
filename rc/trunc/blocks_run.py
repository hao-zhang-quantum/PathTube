#!/usr/bin/env python3
# Command line of the block linked-cluster value (formulas in blocks.py): plan the kept sets, run them on one GPU through wl21.py, combine
# the records into one value per circuit. The text below is also the usage message.
"""Commands of the block linked-cluster value (the formulas are in blocks.py).

  plan N KEPT [M]        JSON on stdout: the blocks of the dropped worldlines of the kept set KEPT (comma list) on the N-qubit circuits.
                         Fields n, m, kept (sorted), dropped (sorted), tiles (blocks.tile on the sorted dropped worldlines, at most M per
                         block, default 4, seed 28, 64 starts), cut (two-qubit gates between blocks), cut_edges, linked_pairs, and
                         configs [{label, kept}]: "base" (K), "b<i>" (K + block i), "p<i>_<j>" (K + blocks i and j) for every linked
                         pair; i and j index tiles from 0. Links are counted on circuit 0: every circuit of a size has the same gate
                         layout (gate F10g checks all 50 circuits at 18q, and at 40q and 65q when GCACHE is set).
  run PLAN OUT K0 K1     every config of PLAN through wl21.py run on circuits K0..K1-1, one GPU, in plan order: rule D with gate-indexed
                         signs (GSIGN=1 always; CCE, CCEJ and SEL are removed), SIGNS sign samples from SEED0 for base and blocks,
                         SIGNS_PAIR (default SIGNS, at most SIGNS) for the pairs; NP, DT, SEED0 must be set (production NP 2, DT c64,
                         SEED0 1000), GPU from the environment. Records in OUT/<label>/vals.jsonl, the log next to them. Before anything
                         is computed: the plan must equal plan(n, kept, m) recomputed; a config whose records hold all of K0..K1-1 is
                         skipped only if those records match the requested rule, S, seed0, NP, dt, kept set and gate-indexed signs (so a
                         rerun completes a stopped run); a config that holds only some of them, or mismatching ones, stops the run.
  combine PLAN DIR       JSON on stdout for the circuits every config holds: circuits, S, S_pair, F0, Fb, first (first order on all S
                         samples of base and blocks), value (times the linked-pair factors F_bc F0 / (F_b F_c), all four from the first
                         S_pair samples of the same seeds), fallback_first, fallback_second (blocks.value); one summary line on stderr.
                         Refuses records whose rule is not D, without gate-indexed signs (gsign), or
                         whose n or kept set disagree with the plan; seed0, NP or dt that differ between configs; base and blocks with
                         different S, pairs with another S or more samples than the blocks; a sample count other than S.
usage: python blocks_run.py plan N KEPT [M] | run PLAN OUT K0 K1 | combine PLAN DIR      (env GZIP or GCACHE for the circuits)"""
import sys, os, json, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "units"), HERE]
import blocks as bl


def plan(n, K, m=4):
    from google_circ import load
    from wl21 import worldlines, worldline_links
    C = load(n, 0); trace, at = worldlines(C); K = [int(x) for x in K]; must = {C["qm"]} | {at["L"][q] for q in C["bf"]}
    assert len(set(K)) == len(K) and all(0 <= w < n for w in K) and must <= set(K) and len(K) < n, \
        "KEPT: distinct worldlines below n that contain the measured and butterfly worldlines and leave at least one dropped"
    K = sorted(K); D = sorted(set(range(n)) - set(K)); L = bl.links(worldline_links(C, trace), D); cut, tiles = bl.tile(D, L, m)
    lp = bl.linked_pairs(L, tiles)
    cfg = ([dict(label="base", kept=K)] + [dict(label=f"b{i}", kept=sorted(K + b)) for i, b in enumerate(tiles)]
           + [dict(label=f"p{i}_{j}", kept=sorted(K + tiles[i] + tiles[j])) for i, j in lp])
    return dict(n=n, m=m, kept=K, dropped=D, tiles=tiles, cut=cut, cut_edges=[list(e) for e in bl.cut_edges(L, tiles)],
                linked_pairs=[list(p) for p in lp], configs=cfg)


def check_plan(P):
    """structure without the circuit: kept and tiles partition the worldlines, dropped is the rest, tiles hold at most m, the linked pairs
    are the block pairs of the cut edges, and the configs are exactly base, b<i>, p<i>_<j> with the kept sets they imply"""
    K, T, lp = P["kept"], P["tiles"], [tuple(p) for p in P["linked_pairs"]]
    assert sorted(K + [w for b in T for w in b]) == list(range(P["n"])) and P["dropped"] == sorted(w for b in T for w in b), "kept and tiles must partition the worldlines"
    assert all(1 <= len(b) <= P["m"] for b in T), "a tile is empty or larger than m"
    bid = {w: i for i, b in enumerate(T) for w in b}
    assert all(bid[a] != bid[b] for a, b in P["cut_edges"]) and lp == sorted({tuple(sorted((bid[a], bid[b]))) for a, b in P["cut_edges"]}), "linked pairs differ from the cut edges"
    want = ([("base", K)] + [(f"b{i}", sorted(K + b)) for i, b in enumerate(T)] + [(f"p{i}_{j}", sorted(K + T[i] + T[j])) for i, j in lp])
    assert [(c["label"], c["kept"]) for c in P["configs"]] == want, "plan configs do not match its tiles and linked pairs"


def held(f):
    """{circuit: record} of a vals.jsonl; refuses a circuit recorded twice"""
    o = {}
    if os.path.exists(f):
        for l in open(f):
            r = json.loads(l); assert r["k"] not in o, (f, "circuit", r["k"], "recorded twice"); o[r["k"]] = r
    return o


def run(P, out, k0, k1):
    check_plan(P); assert P == plan(P["n"], P["kept"], P["m"]), "the plan differs from plan(n, kept, m) recomputed"
    S = int(os.environ.get("SIGNS", "0")); Sp = int(os.environ.get("SIGNS_PAIR", S)); want = set(range(k0, k1))
    assert S > 0 and 0 < Sp <= S and want, "SIGNS > 0, 0 < SIGNS_PAIR <= SIGNS, K0 < K1"
    assert all(os.environ.get(v, "").strip() for v in ("NP", "DT", "SEED0")), "set NP, DT and SEED0 (production: NP 2, DT c64, SEED0 1000)"
    req = lambda c: dict(rule="D", n=P["n"], S=Sp if c["label"][0] == "p" else S, seed0=int(os.environ["SEED0"]), NP=int(os.environ["NP"]),
                         dt=os.environ["DT"], kept_set=c["kept"], gsign=True)
    todo = []
    for c in P["configs"]:                                           # every check before any GPU time is spent
        f = os.path.join(out, c["label"], "vals.jsonl"); h = held(f); have = set(h) & want
        if have == want:
            bad = [k for k in sorted(want) if any(h[k].get(x) != v for x, v in req(c).items())]
            assert not bad, f"{f} holds circuits {k0}-{k1 - 1} with other settings (first: circuit {bad[0]}): remove it or run into another OUT"
            print(f"skip {c['label']}: circuits {k0}-{k1 - 1} already recorded with these settings", flush=True)
        else:
            assert not have, f"{f} holds some of circuits {k0}-{k1 - 1}: remove it or choose other circuits"
            todo.append(c)
    for c in todo:
        d = os.path.join(out, c["label"]); os.makedirs(d, exist_ok=True); e = {k: v for k, v in os.environ.items() if k not in ("CCE", "CCEJ", "SEL")}
        e.update(KEPT=",".join(map(str, c["kept"])), OUT=d, GSIGN="1", SIGNS=str(req(c)["S"]))
        with open(os.path.join(d, f"log_{k0}_{k1}"), "w") as lg:
            r = subprocess.run([sys.executable, os.path.join(HERE, "wl21.py"), "run", str(P["n"]), str(len(c["kept"])), str(k0), str(k1)],
                               env=e, stdout=lg, stderr=subprocess.STDOUT)
        assert r.returncode == 0, f"{c['label']}: wl21.py run exit {r.returncode}, see {lg.name}"
        print(f"done {c['label']} (W {len(c['kept'])}, S {e['SIGNS']})", flush=True)


def combine(P, d):
    check_plan(P); R = {c["label"]: held(os.path.join(d, c["label"], "vals.jsonl")) for c in P["configs"]}
    ks = sorted(set.intersection(*(set(r) for r in R.values()))); assert ks, "no circuit is recorded by every config"
    meta, S1, S2 = None, set(), set()
    for c in P["configs"]:
        for k in ks:
            r = R[c["label"]][k]; m = (r["seed0"], r["NP"], r["dt"]); meta = meta or m
            assert r["rule"] == "D" and r.get("gsign") is True and r["n"] == P["n"] and sorted(r["kept_set"]) == c["kept"], \
                (c["label"], k, "rule D with gate-indexed signs, n and kept set of the plan required")
            assert m == meta, (c["label"], k, "seed0, NP or dt differ between configs", m, meta)
            assert len(r["off_per_sample"]) == r["S"], (c["label"], k, "sample count differs from S"); (S2 if c["label"][0] == "p" else S1).add(r["S"])
    assert len(S1) == 1 and len(S2) <= 1, ("one S for base and blocks, one for the pairs", sorted(S1), sorted(S2))
    S = S1.pop(); Sp = S2.pop() if S2 else None; assert Sp is None or Sp <= S, ("pair runs with more samples than the blocks", Sp, S)
    A = lambda lab, s: np.array([np.mean(R[lab][k]["off_per_sample"][:s]) for k in ks])
    T, lp = P["tiles"], [tuple(p) for p in P["linked_pairs"]]; F0 = A("base", S); Fb = np.stack([A(f"b{i}", S) for i in range(len(T))], 1)
    if lp: o = bl.value(F0, Fb, lp, np.stack([A(f"p{i}_{j}", Sp) for i, j in lp], 1), A("base", Sp), np.stack([A(f"b{i}", Sp) for i in range(len(T))], 1))
    else: o = bl.value(F0, Fb)
    print(f"{P['n']}q W {len(P['kept'])}: {len(T)} blocks, {len(lp)} linked pairs, cut {P['cut']}; {len(ks)} circuits, S {S}, S_pair {Sp}; "
          f"fallback first {o['fallback_first']}, second {o['fallback_second']}", file=sys.stderr, flush=True)
    return dict(circuits=ks, S=S, S_pair=Sp, F0=F0.tolist(), Fb=Fb.tolist(), first=o["first"].tolist(), value=o["value"].tolist(),
                fallback_first=o["fallback_first"], fallback_second=o["fallback_second"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["plan"] and len(a) in (3, 4): print(json.dumps(plan(int(a[1]), a[2].split(","), int(a[3]) if len(a) == 4 else 4)))
    elif a[:1] == ["run"] and len(a) == 5: run(json.load(open(a[1])), a[2], int(a[3]), int(a[4]))
    elif a[:1] == ["combine"] and len(a) == 3: print(json.dumps(combine(json.load(open(a[1])), a[2])))
    else: sys.exit(__doc__)
