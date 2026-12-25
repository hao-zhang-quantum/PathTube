#!/usr/bin/env python3
"""CPU gate K1 of run_gates.sh: the kept-set rule (select_kept.py) and the bookkeeping of the waist driver (waist/twd_meta.py).
One line per check, parsed by waist/tests/check_gates.py:  WL <name>: identical True|False
  K1  the rule on the stored 65-qubit screens (b32_screens.json, base set R32 = largest residence at W = 32) gives the set B32, the added
      five and the removed five; the guards do not change it (rounding-level nulls planted, an exact zero)
  K2  planted importance on synthetic screens: the cliff finds the planted set, the removal takes the planted least important ones; a
      pure-noise screen adds nothing; a pair that does not gain is not swapped; incomplete or non-finite screens are refused
  K3  configs: the screen configurations of R32 match the labels of the stored screens
  K4  waist seeds: mode legacy = the older formula; v2 depends on the absolute seed (not on SEED0), on NEG, on the kept set and on n
  K5  KEPTFILE: a missing circuit, a repeated worldline and a wrong size are refused; the header check refuses other settings (engine
      knobs included), a repeated value and a cut-off row, and accepts its own file
usage: python test_select_kept.py RC      (RC = the rc directory; no environment needed)"""
import sys, os, io, json, contextlib, tempfile, numpy as np
rc = sys.argv[1]; sys.path[:0] = [os.path.join(rc, "trunc"), os.path.join(rc, "waist")]
import select_kept as sk, twd_meta as tm
def line(name, ok): print(f"WL {name}: identical {bool(ok)}", flush=True)
def refused(f, *a, marker=None):
    """f(*a) refuses: an AssertionError, or a twd_meta refusal (exit 3) printing marker"""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): f(*a)
    except AssertionError: return marker is None
    except SystemExit as e: return e.code == tm.REFUSE and (marker is None or marker in buf.getvalue())
    return False

F = json.load(open(os.path.join(rc, "trunc", "tests", "b32_screens.json")))
r = sk.select_v1(F["K"], F["forward"], F["reverse"], F["must"], F["n"])
line("K1 v1 rule on the stored R32 screens gives B32", r["kept"] == F["expect"])
line("K1 added = 57,59,49,61,64 in importance order", r["added"] == [57, 59, 49, 61, 64])
line("K1 removed = 14,15,18,24,40", r["removed"] == [14, 15, 18, 24, 40])
line("K1 cliff ratio 4.16 (2 decimals), next largest 1.62, no nulls", (round(r["cliff_ratio"], 2), round(r["second_ratio"], 2)) == (4.16, 1.62) and r["nulls"] == [])
fwn = dict(F["forward"]); b0 = np.array(fwn["base"])
for j in (0, 1, 2, 6, 43, 51, 58, 62): fwn[f"wl{j}"] = list(b0 + 1e-9)
fwn["wl63"] = list(b0)
rn = sk.select_v1(F["K"], fwn, F["reverse"], F["must"], F["n"])
line("K1 rounding-level nulls and an exact zero planted: still B32, the nine are nulls", rn["kept"] == F["expect"] and rn["nulls"] == [0, 1, 2, 6, 43, 51, 58, 62, 63])

rng = np.random.default_rng(7); K = list(range(10)); must = [0, 1]; n = 20; base = rng.normal(0, 1, 16)
fw = {"base": base}; rv = {"base": base}; big = {13: 0.05, 17: 0.04, 11: 0.03}; tiny = {4: 1e-4, 7: 2e-4, 9: 3e-4}
for j in range(10, n): fw[f"wl{j}"] = base + rng.normal(0, big.get(j, 0.002), 16)
for i in range(2, 10): rv[f"wl{i}"] = base + rng.normal(0, tiny.get(i, 0.01), 16)
r2 = sk.select_v1(K, fw, rv, must, n)
line("K2 planted forward set found", sorted(r2["added"]) == [11, 13, 17])
line("K2 planted least important removed", r2["removed"] == [4, 7, 9])
line("K2 kept set has W entries and keeps the measurement and butterfly worldlines", len(r2["kept"]) == 10 and {0, 1} <= set(r2["kept"]))
line("K2 a screen that does not match the base kept set is refused", refused(sk.select_v1, K, rv, fw, must, n))
fz = {"base": base, **{f"wl{j}": base + rng.normal(0, 3e-4, 16) for j in range(10, n)}}
rz = sk.select_v1(K, fz, rv, must, n); line("K2 a pure-noise forward screen adds nothing", rz["kept"] == K and rz["added"] == [])
rvg = {"base": base, **{f"wl{i}": base + 0.045 for i in range(2, 10)}}; rvg["wl4"] = base + 1e-4   # one kept worldline cheap to drop
rg = sk.select_v1(K, fw, rvg, must, n)                           # added 13 (0.05) pairs with 4; 17 (0.04), 11 (0.03) would cost 0.045
r1 = sk.select_v1(K, {"base": base, **{f"wl{j}": base + (1.0 if j == 13 else rng.normal(0, 3e-4, 16)) for j in range(10, n)}}, rv, must, n)
line("K2 one dominant worldline over a real small tail is added (cliff at the nulls)", r1["added"] == [13] and r1["cliff_at"] == "nulls")
fl3 = {"base": base, **{f"wl{j}": base + {13: 0.05, 17: 0.04, 11: 0.03}.get(j, 1e-13) for j in range(10, n)}}
r3 = sk.select_v1(K, fl3, rv, must, n); line("K2 three flat actors over rounding-level nulls are all added", sorted(r3["added"]) == [11, 13, 17] and r3["cliff_at"] == "nulls")
r0 = sk.select_v1(K, {"base": base, **{f"wl{j}": base + (0.05 if j == 13 else 1e-13) for j in range(10, n)}}, rv, must, n)
line("K2 a single actor over rounding-level nulls is added", r0["added"] == [13])
rzf = sk.select_v1(K, fz, rv, must, n, floor=3e-4); line("K2 pure noise with FLOOR = its sigma adds nothing", rzf["added"] == [] and rzf["cliff_at"] == "none")
rc_ = sk.select_v1(K, {k: v for k, v in fw.items() if k in ("base", "wl11", "wl13", "wl17", "wl12")}, rv, must, n, cand=[11, 12, 13, 17])
line("K2 a forward screen over given candidates (cand)", sorted(rc_["above_cliff"]) == [11, 13, 17])
line("K2 a pair that does not gain is not swapped", rg["added"] == [13] and rg["removed"] == [4] and rg["above_cliff"] == [13, 17, 11])
fm = {k: v for k, v in fw.items() if k != "wl15"}; line("K2 a forward screen with a configuration missing is refused", refused(sk.select_v1, K, fm, rv, must, n))
rm = {k: v for k, v in rv.items() if k != "wl5"}; line("K2 a reverse screen with a configuration missing is refused", refused(sk.select_v1, K, fw, rm, must, n))
fnan = dict(fw); fnan["wl12"] = np.where(np.arange(16) == 3, np.nan, fw["wl12"]); line("K2 a non-finite value is refused", refused(sk.select_v1, K, fnan, rv, must, n))

fwc, rvc = sk.screen_configs(F["K"], F["must"], 65)
line("K3 forward configurations = stored forward labels", sorted(l for l, _, _ in fwc) == sorted(F["forward"]))
line("K3 reverse configurations = stored reverse labels", sorted(l for l, _, _ in rvc) == sorted(F["reverse"]))
line("K3 sizes W+1 forward, W-1 reverse", all(len(k) == W == 33 for l, W, k in fwc if l != "base") and all(len(k) == W == 31 for l, W, k in rvc if l != "base"))

es = 900000
old = lambda k, s, S0, b: es + 100003 * k + 10007 * (s - S0) + 1009 * b
line("K4 legacy = dev2.2 formula", all(tm.waist_seed(es, k, s, S0, b, mode="legacy") == old(k, s, S0, b) for k in (0, 3) for s in (1000, 1003) for S0 in (1000, 1002) for b in range(3)))
v = lambda **a: tm.waist_seed(es, a.get("k", 0), a.get("s", 1000), a.get("S0", 1000), a.get("b", 0), a.get("neg", False), a.get("K", F["expect"]), "v2", a.get("n", 65))
line("K4 v2 independent of SEED0", v(S0=1000) == v(S0=990))
line("K4 v2 differs with the seed, NEG, the kept set, the branch, the circuit, n", len({v(), v(s=1001), v(neg=True), v(K=F["K"]), v(b=1), v(k=1), v(n=40)}) == 7)
line("K4 v2 does not depend on the order of the kept set", v(K=F["expect"][::-1]) == v())
line("K4 v2 fits 31 bits", all(0 <= v(s=s) < 2 ** 31 for s in range(1000, 1100)))
line("K4 unknown mode refused", refused(tm.waist_seed, es, 0, 1000, 1000, 0, False, None, "v3", marker="@@BAD_SETTING@@"))
line("K4 v2 without n refused", refused(tm.waist_seed, es, 0, 1000, 1000, 0, False, F["expect"], "v2", 0))

d = tempfile.mkdtemp(); kf = os.path.join(d, "kf.txt"); A = ",".join(map(str, F["expect"]))
open(kf, "w").write(f"# test\n0: {A}\n1: {A}\n"); line("K5 KEPTFILE read", tm.read_keptfile(kf, 32, [0, 1], 65) == {0: F["expect"], 1: F["expect"]})
line("K5 KEPTFILE missing circuit refused", refused(tm.read_keptfile, kf, 32, [0, 1, 2], 65, marker="no kept set for circuits [2]"))
line("K5 KEPTFILE worldline outside 0..n-1 refused", refused(tm.read_keptfile, kf, 32, [0, 1], 60, marker="outside 0..59"))
open(kf, "w").write(f"0: {A},{F['expect'][0]}\n"); line("K5 KEPTFILE repeated worldline refused", refused(tm.read_keptfile, kf, 32, [0], 65, marker="@@BAD_KEPTFILE@@"))
open(kf, "w").write(f"0: {A}\n0: {A}\n"); line("K5 KEPTFILE circuit twice refused", refused(tm.read_keptfile, kf, 32, [0], 65, marker="circuit 0 twice"))
env = {"W1F16": "1", "PHASE16": "1", "FUSE": "5", "W1SLICES": "3", "HG_GROW": "0"}
h = tm.header(65, 32, 26, 0.062, 2, "complex64", es, 4, F["expect"], True, False, "", "v2", 1000, env); p = os.path.join(d, "values_U.tsv")
row = "65\t32\t0\t1000\t0\t0.062\t2\t1\t1\t1\t28\t0\tabcdef01\t12345678\n"
open(p, "w").write(h + "\n" + row); line("K5 own header accepted, done rows read", tm.check_resume(p, h) == {(0, 1000, 0)})
line("K5 other settings refused", refused(tm.check_resume, p, h.replace("NEG=0", "NEG=1"), marker="@@HEADER_MISMATCH@@"))
line("K5 an explicit default engine knob is the same setting", tm.header(65, 32, 26, 0.062, 2, "complex64", es, 4, F["expect"], True, False, "", "v2", 1000, dict(env, HG_XSYM="1", SEL="res")) == h)
line("K5 another engine knob refused", refused(tm.check_resume, p, tm.header(65, 32, 26, 0.062, 2, "complex64", es, 4, F["expect"], True, False, "", "v2", 1000, dict(env, PHASE16="0")), marker="@@HEADER_MISMATCH@@"))
line("K5 another SEED0 refused", refused(tm.check_resume, p, tm.header(65, 32, 26, 0.062, 2, "complex64", es, 4, F["expect"], True, False, "", "v2", 1004, env)))
line("K5 KEPT order does not matter", tm.header(65, 32, 26, 0.062, 2, "complex64", es, 4, F["expect"][::-1], True, False, "", "v2", 1000, env) == h)
open(p, "a").write(row[:30]); line("K5 cut-off row refused", refused(tm.check_resume, p, h, marker="@@PARTIAL_ROW@@"))
open(p, "w").write(h + "\n" + row + row); line("K5 repeated value refused", refused(tm.check_resume, p, h, marker="@@DUPLICATE_ROW@@"))
open(p, "w").write(h + "\n" + "\t".join(row.split("\t")[:11]) + "\n"); line("K5 an 11-field (pre-dev2.3) row refused", refused(tm.check_resume, p, h, marker="11 fields"))
line("K5 work tag changes with the waist seed and the output file", len({tm.work_tag(h, 0, 1000, 0, 1, "a/v.tsv"), tm.work_tag(h, 0, 1000, 0, 2, "a/v.tsv"), tm.work_tag(h, 0, 1000, 0, 1, "b/v.tsv")}) == 3)
print("@@GATE_DONE@@", flush=True)
