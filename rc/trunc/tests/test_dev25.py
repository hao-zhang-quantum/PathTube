#!/usr/bin/env python3
"""CPU gate F8 of run_gates.sh: the per-circuit selection and the two-family value (rc/trunc/frontier.py: iterate, chain, load_cce,
average_families). One line per check, parsed by waist/tests/check_gates.py:
  WL <name>: identical True|False          WL <name>: max |diff| <x> over <n> values
The stored references (dev25_fixture.json) come from the scripts that made the production runs (pc_a21.py and others, not in this package);
labels such as A20, A21, D14 or p8w24 in the output name those runs.
  F8a  per-circuit selection: frontier.iterate on the synthetic screener (synth_dev25.py) reproduces, round by round (set, added, removed,
       why) and in its final set, the selection loop of the production script in five cases: converged after 1, 2 and 6 screens, a cycle, MAXR
  F8b  the chain is unchanged: frontier.chain on synthetic screens (12 worldlines down to 6) gives, step by step (W, set, stop, screens, 16
       toggles), the stored trajectories of the version in which it was introduced (dev2.4), in cases whose steps end converged, in a
       cycle and at MAXR
  F8e  the production choices: stored per-circuit selections at 40 qubits, W24 and W20 (100 selections, converged, cycle and MAXR stops)
       replayed through frontier.iterate with a screener returning the stored rms: every round's added, removed, stop and the final set
       equal the production record (a regression, not an independent check: production used the same frontier.step and
       select_kept.select_v1); and the toggle cut: on the W20 rows (20 dropped worldlines) top_toggles of the stored last forward screen
       is the set of the 16 largest rms, the 4 smallest left out
  F8c  the two-family value on stored 40-qubit W24 records (wl21 CCE=1, 8 samples): load_cce reads both families (one kept set for every
       circuit in the common family, one per circuit in the other; S 8, seed 1000, NP 4, c64, all 16 dropped toggled in both), the corrected
       values and their mean equal the stored reference to 1e-12 (a regression: the reference was computed with the same
       cluster_correction, whose independent check is F7), and the correlation with the exact 40-qubit values is 0.969 (3 decimals; needs
       GCACHE, otherwise one SKIP line that check_gates counts as a skip)
  F8d  refusals: load_cce refuses a duplicate circuit, a record of another W and a family whose records differ in seed0; average_families
       refuses one family
usage: python test_dev25.py RC      (RC = the rc directory; env GCACHE for the last F8c line)"""
import sys, os, json, tempfile, numpy as np
rc = sys.argv[1]; sys.path[:0] = [os.path.join(rc, "units"), os.path.join(rc, "trunc"), os.path.join(rc, "trunc", "tests")]
import frontier as fr
from synth_dev25 import SynthScreener
def line(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def diff(name, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)); assert a.shape == b.shape and a.size > 0
    print(f"WL {name}: max |diff| {np.abs(a - b).max():.3e} over {a.size} values", flush=True)
def refuses(f):
    try: f()
    except AssertionError: return True
    return False
F = json.load(open(os.path.join(rc, "trunc", "tests", "dev25_fixture.json")))
line("F8a the fixture comes from pc_a21.py 16ee7884 and has five cases", F["pc_a21_md5"].startswith("16ee7884") and len(F["synth"]) == 5)
for c in F["synth"]:
    K, why, r, fw, rv, rec = fr.iterate(SynthScreener(16, range(1000, 1008), c["case"]), list(range(10)), [0, 1], 16)
    got = [dict(set=x["set"], added=x["added"], removed=x["removed"], why=x["why"]) for x in rec]
    line(f"F8a case {c['case']} ({c['why']} after {len(c['rounds'])} screens): iterate = pc_a21 select_one round by round", got == c["rounds"] and K == c["final"] and why == c["why"] and r == len(c["rounds"]))
G = F["chain24"]; stops = {x[2] for c in G["cases"] for x in c["traj"][1:]}
line(f"F8b the fixture holds dev2.4's chain (md5 9c2680a3) with converged, cycle and maxr steps ({len(G['cases'])} cases)", G["md5"].startswith("9c2680a3") and {"converged", "cycle", "maxr"} <= stops)
ok = all([[W, K, why, r, tg] for W, K, why, r, tg in fr.chain(SynthScreener(16, range(1000, 1008), c["case"]), list(range(12)), 6, [0, 1], log=lambda x: None)] == c["traj"] for c in G["cases"])
line("F8b today's chain = dev2.4's chain on every stored case, step by step (W, set, stop, screens, toggles)", ok)
class Replay:
    def __init__(self, row): self.n = row["n"]; self.R = {tuple(r["set"]): r for r in row["rounds"]}
    def screens(self, K, must):
        r = self.R[tuple(K)]; fw = {"base": [0.0], **{f"wl{j}": [v] for j, v in r["fw"].items()}}; rv = {"base": [0.0], **{f"wl{i}": [v] for i, v in r["rv"].items()}}; return fw, rv
for lab, rows in F["replay"].items():
    ok = True
    for row in rows:
        K, why, nr, _, _, rec = fr.iterate(Replay(row), row["start"], row["must"], row["n"])
        ok &= K == row["final"] and why == row["why"] and [(x["added"], x["removed"], x["why"]) for x in rec] == [(x["added"], x["removed"], x["why"]) for x in row["rounds"]]
    st = sorted({r["why"] for r in rows})
    line(f"F8e iterate replays the production per-circuit selections {lab} ({len(rows)} circuits; stops {', '.join(st)}) round by round", ok and len(rows) == 50)
ok = True
for row in F["replay"]["p8w20"]:
    fw = {int(j): v for j, v in row["rounds"][-1]["fw"].items()}; assert len(fw) == 20
    tab = {"base": [0.0], **{f"wl{j}": [v] for j, v in fw.items()}}; top = sorted(fw, key=lambda j: -fw[j])
    ok &= set(fr.top_toggles(tab, 16)) == set(top[:16]) and not set(fr.top_toggles(tab, 16)) & set(top[16:])
line("F8e the toggle cut on the 50 p8w20 final screens (20 dropped): top_toggles(16) = the 16 largest rms, the 4 smallest left out", ok)
X = F["w24"]; tmp = tempfile.mkdtemp()
for lab in ("common", "per_circuit"):
    with open(os.path.join(tmp, f"{lab}.jsonl"), "w") as fh: fh.writelines(json.dumps(r) + "\n" for r in X[lab])
(a0, aj, Ka, ma), (b0, bj, Kb, mb) = (fr.load_cce(os.path.join(tmp, f"{lab}.jsonl"), 40, 24, meta=True) for lab in ("common", "per_circuit"))
want = dict(S=8, seed0=1000, NP=4, dt="c64", toggles=16, all_toggled=True)
line("F8c load_cce: 50 circuits x 8 samples x 16 toggles in both families (S 8, seed 1000, NP 4, c64, all dropped toggled); one common set, per-circuit sets differ on some circuits",
     a0.shape == b0.shape == (50, 8) and aj.shape == bj.shape == (50, 8, 16) and all(ma[f] == mb[f] == v for f, v in want.items()) and len({tuple(d) for d in ma['dropped']}) == 1 and len({tuple(k) for k in Ka}) == 1 and len({tuple(k) for k in Kb}) > 1)
ca, cb = fr.cluster_correction(a0, aj), fr.cluster_correction(b0, bj); v = fr.average_families(ca, cb); R = X["ref"]
diff("F8c corrected values of both families and their mean vs the D14 reference", list(ca["value"]) + list(cb["value"]) + list(v), R["common"] + R["per_circuit"] + R["value"])
if os.environ.get("GCACHE"):
    from google_circ import published_offdiag
    E = np.array(published_offdiag(40)[:50]); r = np.corrcoef(v, E)[0, 1]
    line(f"F8c two-family value vs the exact 40q values: rho {r:.3f} = D14 0.969 (common {np.corrcoef(ca['value'], E)[0, 1]:.3f}, per-circuit {np.corrcoef(cb['value'], E)[0, 1]:.3f})", round(r, 3) == 0.969)
else: print("SKIP F8c exact 40q values (GCACHE not set; they come from the 40q cache meta.json)", flush=True)
dup = os.path.join(tmp, "dup.jsonl")
with open(dup, "w") as fh: fh.writelines(json.dumps(r) + "\n" for r in X["common"] + X["common"][:1])
oth = os.path.join(tmp, "oth.jsonl")
with open(oth, "w") as fh: fh.writelines(json.dumps(dict(r, W=26)) + "\n" for r in X["common"])
mix = os.path.join(tmp, "mix.jsonl")
with open(mix, "w") as fh: fh.writelines(json.dumps(dict(r, seed0=1008) if r["k"] == 7 else r) + "\n" for r in X["common"])
line("F8d load_cce refuses a duplicate circuit, another W and mixed seeds in one family; average_families refuses a single family",
     refuses(lambda: fr.load_cce(dup, 40, 24)) and refuses(lambda: fr.load_cce(oth, 40, 24)) and refuses(lambda: fr.load_cce(mix, 40, 24)) and refuses(lambda: fr.average_families(ca)))
print("@@GATE_DONE@@", flush=True)
