#!/usr/bin/env python3
"""G5 (regression): this code must reproduce, digit for digit in the table format (%.12e), the stored values of circuits 0 and 1 in
ref_expG_18q.json (exact, pt_block / pt_layer / pt_rmid / pt_layer_pf at m = 2600, mps at chi = 16, pt_layer_pfno and pt_pfno_B at
m = 10000; NSAMP 20, RS 4, W 3), produced by the separate driver rc/units/rho_google.py under numpy 2.0.2. That numpy version is
required: a truncated run near a tie at the threshold depends on the last bit, so another numpy changes small values such as
pt_layer at m = 2600, whose C4 is about 1e-10, by far more than rounding.
usage: gate_g5_regress.py [nproc]"""
import sys, os, json
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, ".."))
os.environ.update(NSAMP="20", RS="4", W="3")
import rc_compare
REF = json.load(open(os.path.join(here, "ref_expG_18q.json")))
JOBS = [(["pt_block", "pt_layer", "pt_rmid", "pt_layer_pf", "mps"], [2600], [16]), (["pt_layer_pfno", "pt_pfno_B"], [10000], [16])]
def job(a):
    k, j = a; rc_compare.METHODS = JOBS[j][0]; return k, rc_compare.task((18, k, JOBS[j][1], JOBS[j][2]))[2]
if __name__ == "__main__":
    import numpy as np
    if np.__version__ != REF["numpy"]:
        print(f"GATE G5 FAIL: numpy {np.__version__}, the recorded values were produced with numpy {REF['numpy']} ({REF['numpy_note']})"); sys.exit(1)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p: res = p.map(job, [(k, j) for k in (0, 1) for j in range(len(JOBS))])
    got = {}
    for k, o in res: got.setdefault(str(k), {}).update(o)
    bad = []; n = 0
    for k, row in REF["rows"].items():
        for c, want in row.items():
            have = f"{got[k][c]:.12e}"; n += 1; print(f"NUM G5_c{k}_{c} {got[k][c]:.17g}")
            if have != want: bad.append(f"c{k} {c}: {have} vs {want}")
    for k in sorted(got):
        for c in sorted(x for x in got[k] if x.startswith("kept_")): print(f"NUM G5_c{k}_{c} {got[k][c]:.17g}")
    print(f"GATE G5 {'PASS' if not bad else 'FAIL'}: {n - len(bad)}/{n} recorded values reproduced in %.12e" + ("".join(f"\n   {b}" for b in bad)))
    sys.exit(0 if not bad else 1)
