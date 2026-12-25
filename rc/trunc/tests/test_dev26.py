#!/usr/bin/env python3
"""CPU gate F10 of run_gates.sh: the block linked-cluster value (rc/trunc/blocks.py) and the planning and combining commands
(blocks_run.py). One line per check, parsed by waist/tests/check_gates.py:
  WL <name>: identical True|False          WL <name>: max |diff| <x> over <n> values          SKIP F10<x> ... (no GCACHE)
The stored references (dev26_fixture.json) come from the scripts that made the production runs, which are not in this package; labels such
as a28, a29, a30, a32 and t24, t18A, T, B, V20 in the output name those runs and their base sets (tNN: 40 qubits, W = NN; T, B, V20: 65).
  F10a tiling: blocks.tile on the stored links reproduces the stored tiling and its cut on all ten cells (16 or 18 toggles, or all dropped
       worldlines; a regression)
  F10b links: blocks.links(wl21.worldline_links) on circuit 0 equals the stored links, counted by a separate loop over worldlines (two
       counting codes; needs GCACHE, otherwise one SKIP line per cell)
  F10c value: blocks.value on the stored per-circuit F0, F_b (8 samples) reproduces the stored product with additive fallback to 1e-12
       and its fallback count (a regression), and the stored correlation to 3 decimals (40 qubits against the exact values, 65 qubits
       against the processor; needs GCACHE, otherwise one SKIP line per cell)
  F10d properties on synthetic values (independent of the stored data): one block returns F_b; independent blocks (F_b = F0 r_b, the
       full value F0 prod r_b) are exact at first order while the additive sum is not; pair-interacting blocks (F_bc = F0 r_b r_c s_bc,
       the full value F0 prod r prod s) are exact at second order; a ratio <= 0 gives the additive sum on that circuit and counts it;
       a second-order factor <= 0 gives the first-order value there and counts it
  F10e cut_edges and linked_pairs on a hand-made eight-worldline example; sizes balanced at most m
  F10f refusals: Fb not (ncirc, nblocks), F0 = 0, pairs without Fbc, Fbc without pairs, a pair (i, i) or out of range, repeated toggles
  F10g blocks_run.plan on 18 qubits (needs GZIP): the residence set W 8 with blocks of at most 5 gives the stored tiles, cut and linked pair,
       and configs base, b0, b1, p0_1 with the kept sets they imply; the gate layout (worldline links, measured qubit, butterfly, echo depth)
       is the same on all 50 circuits at 18 qubits (and 40, 65 with GCACHE: plan counts links on circuit 0); plan refuses a kept set without
       the measured or a butterfly worldline, with a repeated worldline, or with every worldline; check_plan refuses an edited kept set,
       a missing pair config, and a linked pair removed together with its config
  F10h blocks_run.combine on synthetic records (a hand-made plan with three tiles and linked pairs (0, 1), (1, 2), so a swapped block
       column or pair shows; 3 circuits, S 3 for base and blocks, S 2 for the pairs): F0, the F_b columns, first order and value = the
       hand-built means and blocks.value on them (first order on 3 samples, pair factors on the first 2); only circuits every config
       holds; accepts the unedited records and refuses a wrong kept set, a block with another S, pairs with more samples than the
       blocks, another seed0, NP or dt, rule D-CCE1, gsign missing or False, a circuit recorded twice, a sample count other than S
  F10i second order against stored results (two 40-qubit cells, all on 8 samples; one 65-qubit cell, first order on 8 and factors on the
       first 4, through F0p / Fbp): blocks.value = the stored value to 1e-12 with its fallback count, and the stored correlation to 3
       decimals (needs GCACHE, otherwise one SKIP line per cell)
usage: python test_dev26.py RC      (RC = the rc directory; env GZIP, required; GCACHE for F10b and the F10c, F10i correlations)"""
import sys, os, json, shutil, tempfile, numpy as np
rc = sys.argv[1]; sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc"), os.path.join(rc, "trunc", "tests")]
import blocks as bl, blocks_run as br
def line(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape and a.size > 0
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)
def refuses(f):
    try: f()
    except AssertionError: return True
    return False
F = json.load(open(os.path.join(rc, "trunc", "tests", "dev26_fixture.json"))); G = os.environ.get("GCACHE")
SRC = {"a28_prep.py": "e5858864", "a29_prep.py": "14a8f43d", "read_a29.py": "b4387520", "a28_design.json": "63845167", "a29_design.json": "09f90f05",
       "read_a30.py": "f0f6fd10", "a30_design.json": "fa8b97a8", "read_a32.py": "b416b2b1", "a32_design.json": "1cc4cea0"}
line(f"F10 the fixture holds 10 cells (6 with block values) and 3 second-order cells built from a28_prep {SRC['a28_prep.py']}, a29_prep {SRC['a29_prep.py']}, read_a29 {SRC['read_a29.py']}, read_a30 {SRC['read_a30.py']}, read_a32 {SRC['read_a32.py']} and the designs",
     len(F["cells"]) == 10 and sum("value" in c for c in F["cells"]) == 6 and [c["cell"] for c in F["second"]] == ["t18A", "t20A", "T"] and F["sources"] == SRC)
if G:
    from google_circ import load, published_offdiag, device_offdiag
    from wl21 import worldlines, worldline_links
    E40, Dv = np.array(published_offdiag(40)[:50]), np.array(device_offdiag(65)[:50]); A0 = {}
for c in F["cells"]:
    tag = f"{c['src']} {c['cell']} ({c['n']}q, {len(c['toggles'])} toggles)"; L = {(a, b): v for a, b, v in c["links"]}
    cA, T = bl.tile(c["toggles"], L, 4, 28)
    line(f"F10a {tag}: tile = the experiment's tiling A, cut {c['cut']} gates", T == c["tiling"] and cA == c["cut"] == bl.cut(L, [set(b) for b in T]))
    if G:
        if c["n"] not in A0: C = load(c["n"], 0); A0[c["n"]] = worldline_links(C, worldlines(C)[0])
        line(f"F10b {tag}: links from wl21.worldline_links = the experiment's count ({len(L)} pairs, {sum(L.values())} gates)", bl.links(A0[c["n"]], c["toggles"]) == L)
    else: print(f"SKIP F10b {tag} links (GCACHE not set; the circuit comes from the cache)", flush=True)
    if "value" not in c: continue
    o = bl.value(c["F0"], c["Fb"])
    diff(f"F10c {tag}: first-order value vs the readout's product ({len(c['tiling'])} blocks)", o["value"], c["value"])
    line(f"F10c {tag}: fallback count {c['fallback']}", o["fallback_first"] == c["fallback"] and o["fallback_second"] == 0 and np.array_equal(o["value"], o["first"]))
    if G:
        Y = E40 if c["ref_against"] == "exact" else Dv; r = np.corrcoef(o["value"], Y)[0, 1]
        line(f"F10c {tag}: rho {r:.3f} against the {c['ref_against']} values = readout {c['ref_corr']:.3f}", round(r, 3) == c["ref_corr"])
    else: print(f"SKIP F10c {tag} correlation (GCACHE not set)", flush=True)
g = np.random.default_rng(26); nc, nb = 50, 5; F0 = -g.uniform(0.01, 0.05, nc); r = g.uniform(0.3, 1.2, (nc, nb)); Fb = F0[:, None] * r
diff("F10d one block: value = F_b", bl.value(F0, Fb[:, :1])["value"], Fb[:, 0])
o = bl.value(F0, Fb); true = F0 * r.prod(1)
diff("F10d independent blocks: first order = F0 prod r_b", o["value"], true)
line(f"F10d independent blocks: the additive sum is off (max relative error {np.max(np.abs(o['additive'] / true - 1)):.2f} > 0.1)", np.max(np.abs(o["additive"] / true - 1)) > 0.1)
P = [(0, 1), (1, 2), (3, 4)]; s = g.uniform(0.6, 1.4, (nc, len(P))); Fbc = np.stack([F0 * r[:, i] * r[:, j] * s[:, q] for q, (i, j) in enumerate(P)], 1)
o2 = bl.value(F0, Fb, P, Fbc); diff("F10d pair-interacting blocks: second order = F0 prod r prod s", o2["value"], true * s.prod(1))
line("F10d pair-interacting blocks: first order misses prod s (max relative error > 0.1)", np.max(np.abs(o2["first"] / (true * s.prod(1)) - 1)) > 0.1 and o2["fallback_first"] == o2["fallback_second"] == 0)
Fb3 = Fb.copy(); Fb3[7, 2] = -Fb3[7, 2]; o3 = bl.value(F0, Fb3)
line("F10d a ratio <= 0 on circuit 7: the additive sum there, first order elsewhere, counted once",
     o3["fallback_first"] == 1 and o3["value"][7] == F0[7] + (Fb3[7] - F0[7]).sum() and np.allclose(np.delete(o3["value"], 7), np.delete(true, 7), rtol=1e-13, atol=0))
Fbc4 = Fbc.copy(); Fbc4[11, 1] = -Fbc4[11, 1]; Fbc4[7, 0] = -Fbc4[7, 0]; o4 = bl.value(F0, Fb, P, Fbc4); o5 = bl.value(F0, Fb3, P, Fbc)
line("F10d second-order factors <= 0 on circuits 7 and 11: the first-order value there, counted twice", o4["fallback_second"] == 2 and o4["value"][11] == o4["first"][11] and o4["value"][7] == o4["first"][7]
     and np.allclose(np.delete(o4["value"], [7, 11]), np.delete(true * s.prod(1), [7, 11]), rtol=1e-13, atol=0))
line("F10d a first-order ratio <= 0 on circuit 7 with pairs: the additive sum there (no second-order factor), counted in fallback_first only; second order elsewhere",
     o5["fallback_first"] == 1 and o5["fallback_second"] == 0 and o5["value"][7] == o5["additive"][7] and np.allclose(np.delete(o5["value"], 7), np.delete(true * s.prod(1), 7), rtol=1e-13, atol=0))
Lh = {(0, 1): 2, (1, 2): 1, (2, 3): 3, (3, 4): 1, (0, 5): 1, (6, 7): 2}; Bh = [[0, 1], [2, 3], [4, 5], [6, 7]]
line("F10e cut_edges and linked_pairs on eight worldlines in blocks [0 1] [2 3] [4 5] [6 7]: edges (0,5) (1,2) (3,4), pairs (0,1) (0,2) (1,2), block 3 unlinked, cut 3",
     bl.cut_edges(Lh, Bh) == [(0, 5), (1, 2), (3, 4)] and bl.linked_pairs(Lh, Bh) == [(0, 1), (0, 2), (1, 2)] and bl.cut(Lh, [set(b) for b in Bh]) == 3)
line("F10e sizes: 22 -> [4 4 4 4 3 3], 20 -> 5 x 4, 41 -> 8 x 4 + 3 x 3, 3 -> [3]",
     bl.sizes(22) == [4, 4, 4, 4, 3, 3] and bl.sizes(20) == [4] * 5 and bl.sizes(41) == [4] * 8 + [3] * 3 and bl.sizes(3) == [3])
line("F10f value refuses Fb of the wrong shape, F0 = 0, pairs without Fbc, Fbc without pairs, a pair (2, 2) and one out of range; tile refuses repeated toggles",
     refuses(lambda: bl.value(F0, Fb[:40])) and refuses(lambda: bl.value(F0, Fb[:, 0])) and refuses(lambda: bl.value(np.where(np.arange(nc) == 3, 0.0, F0), Fb))
     and refuses(lambda: bl.value(F0, Fb, P)) and refuses(lambda: bl.value(F0, Fb, (), Fbc)) and refuses(lambda: bl.value(F0, Fb, [(2, 2)], Fbc[:, :1]))
     and refuses(lambda: bl.value(F0, Fb, [(3, 5)], Fbc[:, :1])) and refuses(lambda: bl.tile([1, 2, 2], {})))
from google_circ import load
from wl21 import Trunc, worldlines as wls, worldline_links as wll
K8 = Trunc(load(18, 0), 8).K; P8 = br.plan(18, K8, 5)
line(f"F10g plan 18q W 8 M 5: tiles [0 1 2 3 4] [8 9 15 16 17], cut 1, linked pair (0, 1); configs base, b0, b1, p0_1 with the kept sets they imply",
     K8 == [5, 6, 7, 10, 11, 12, 13, 14] and P8["tiles"] == [[0, 1, 2, 3, 4], [8, 9, 15, 16, 17]] and P8["cut"] == 1 and P8["linked_pairs"] == [[0, 1]]
     and [c["label"] for c in P8["configs"]] == ["base", "b0", "b1", "p0_1"] and P8["configs"][3]["kept"] == list(range(18)) and P8["configs"][1]["kept"] == sorted(K8 + [0, 1, 2, 3, 4]))
def layout(nq):
    C0 = load(nq, 0); A = wll(C0, wls(C0)[0])
    return all(np.array_equal(A, wll(C, wls(C)[0])) and (C["qm"], C["bf"], C["d"]) == (C0["qm"], C0["bf"], C0["d"]) for C in (load(nq, k) for k in range(1, 50)))
LQ = (18, 40, 65) if G else (18,)
line(f"F10g the gate layout (worldline links, measured qubit, butterfly, echo depth) is the same on all 50 circuits at {', '.join(f'{q}q' for q in LQ)}", all(layout(q) for q in LQ))
C18 = load(18, 0); at18 = wls(C18)[1]; must18 = sorted({C18["qm"]} | {at18["L"][q] for q in C18["bf"]}); D8 = sorted(set(range(18)) - set(K8))
line(f"F10g plan refuses a kept set without the measured or a butterfly worldline ({must18} each swapped for a dropped one), with a repeated worldline, or with every worldline",
     len(must18) == 2 and all(refuses(lambda w=w: br.plan(18, [x for x in K8 if x != w] + [D8[0]], 5)) for w in must18)
     and refuses(lambda: br.plan(18, K8 + [K8[0]], 5)) and refuses(lambda: br.plan(18, list(range(18)), 5)))
Pe = json.loads(json.dumps(P8)); Pe["configs"][2]["kept"] = Pe["configs"][2]["kept"][:-1]; Pf = json.loads(json.dumps(P8)); Pf["configs"] = Pf["configs"][:3]
Pg = json.loads(json.dumps(P8)); Pg["linked_pairs"] = []; Pg["configs"] = Pg["configs"][:3]
line("F10g check_plan refuses an edited kept set, a missing pair config, and a plan whose linked pair and its config were both removed (the cut edge still joins the blocks)",
     refuses(lambda: br.check_plan(Pe)) and refuses(lambda: br.check_plan(Pf)) and refuses(lambda: br.check_plan(Pg)))
g = np.random.default_rng(27); T0 = tempfile.mkdtemp(prefix="dev26_F10h_")
def write(d, P, S=3, Sp=2, ks=(0, 1, 2), edit=None, Smap={}):
    shutil.rmtree(d, ignore_errors=True)
    for c in P["configs"]:
        os.makedirs(os.path.join(d, c["label"]))
        for k in ks:
            s_ = Smap.get(c["label"], Sp if c["label"][0] == "p" else S); r = dict(n=18, k=k, NP=2, dt="c64", rule="D", S=s_, seed0=1000, gsign=True, kept_set=c["kept"], off_per_sample=(-g.uniform(0.01, 0.2, s_)).tolist())
            if edit: edit(c["label"], k, r)
            open(os.path.join(d, c["label"], "vals.jsonl"), "a").write(json.dumps(r) + "\n")
T3 = [[0, 1, 2, 3], [4, 8, 9], [15, 16, 17]]; L3 = [(0, 1), (1, 2)]               # a hand-made plan: three tiles, cut edges (3, 4), (9, 15)
P3 = dict(n=18, m=4, kept=K8, dropped=D8, tiles=T3, cut=2, cut_edges=[[3, 4], [9, 15]], linked_pairs=[list(p) for p in L3],
          configs=[dict(label="base", kept=K8)] + [dict(label=f"b{i}", kept=sorted(K8 + b)) for i, b in enumerate(T3)] + [dict(label=f"p{i}_{j}", kept=sorted(K8 + T3[i] + T3[j])) for i, j in L3])
br.check_plan(P3); d0 = os.path.join(T0, "ok"); write(d0, P3); o = br.combine(P3, d0); h = {c["label"]: br.held(os.path.join(d0, c["label"], "vals.jsonl")) for c in P3["configs"]}
mm = lambda l, s_: np.array([np.mean(h[l][k]["off_per_sample"][:s_]) for k in range(3)]); Fb3 = np.stack([mm(f"b{i}", 3) for i in range(3)], 1)
ref = bl.value(mm("base", 3), Fb3, L3, np.stack([mm("p0_1", 2), mm("p1_2", 2)], 1), mm("base", 2), np.stack([mm(f"b{i}", 2) for i in range(3)], 1))
diff("F10h combine on synthetic records (three blocks, pairs (0, 1), (1, 2)) = the hand-built F0, F_b columns, first order and value (first order on 3 samples, pair factors on the first 2)",
     np.concatenate([o["F0"], np.ravel(o["Fb"]), o["first"], o["value"]]), np.concatenate([mm("base", 3), Fb3.ravel(), ref["first"], ref["value"]]))
d1 = os.path.join(T0, "part"); write(d1, P3); f = os.path.join(d1, "b1", "vals.jsonl"); L1 = open(f).readlines(); open(f, "w").write("".join(L1[:2]))
line("F10h combine keeps only the circuits every config holds (b1 holds 0 and 1: circuits [0, 1], S 3, S_pair 2)", (lambda q: q["circuits"] == [0, 1] and q["S"] == 3 and q["S_pair"] == 2)(br.combine(P3, d1)))
def bad(edit=None, S=3, Sp=2, dup=False, Smap={}):
    d = os.path.join(T0, "bad"); write(d, P3, S, Sp, edit=edit, Smap=Smap)
    if dup: f = os.path.join(d, "b0", "vals.jsonl"); L0 = open(f).readlines(); open(f, "a").write(L0[0])
    return refuses(lambda: br.combine(P3, d))
def ed(lab, key, val, k0=1):
    def e(l, k, r):
        if l == lab and k == k0: r[key] = val(r) if callable(val) else val
    return e
line("F10h combine accepts the unedited records, and refuses a wrong kept set, a block with another S, pairs with more samples than the blocks, another seed0, NP or dt, rule D-CCE1, "
     "gsign missing or False, a circuit recorded twice, a sample count other than S",
     not bad() and bad(ed("b0", "kept_set", K8)) and bad(Smap={"b1": 4}) and bad(S=2, Sp=3) and bad(ed("p0_1", "seed0", 1004)) and bad(ed("b2", "NP", 4)) and bad(ed("base", "dt", "c128"))
     and bad(ed("b1", "rule", "D-CCE1")) and bad(ed("p1_2", "gsign", None)) and bad(ed("b0", "gsign", False)) and bad(dup=True) and bad(ed("base", "off_per_sample", lambda r: r["off_per_sample"][:2])))
shutil.rmtree(T0)
for c in F["second"]:
    tag = f"{c['src']} {c['cell']} ({c['n']}q, {len(c['Fb'][0])} blocks, {len(c['pairs'])} linked pairs, factors on {c['S_pair']} of {c['S']} samples)"
    o = bl.value(c["F0"], c["Fb"], c["pairs"], c["Fbc"], c["F0p"] if c["S_pair"] < c["S"] else None, c["Fbp"] if c["S_pair"] < c["S"] else None)
    diff(f"F10i {tag}: second-order value vs the readout's V2b", o["value"], c["value"])
    line(f"F10i {tag}: fallback count {c['fallback']} (first plus second)", o["fallback_first"] + o["fallback_second"] == c["fallback"])
    if G:
        Y = E40 if c["ref_against"] == "exact" else Dv; r = np.corrcoef(o["value"], Y)[0, 1]
        line(f"F10i {tag}: rho {r:.3f} against the {c['ref_against']} values = readout {c['ref_corr']:.3f}", round(r, 3) == c["ref_corr"])
    else: print(f"SKIP F10i {tag} correlation (GCACHE not set)", flush=True)
print("@@GATE_DONE@@", flush=True)
