#!/usr/bin/env python3
"""G6 (fixed numbers): every NUM line of this run must equal, character for character, the registered value in
fixed_numbers_<version>.json, registered on one host from a run in which G0-G5 all passed (REGISTER=1). Bitwise identity holds
on the registering host (same numpy and BLAS, one thread); on another host G6 reports the mismatch and compares at relative 1e-10
instead (the host is GATE_HOST_LABEL when set, else the host name). The registered numbers include the md5 of the rc_*.py sources
(G0_src_md5), so any edit of those files, comments included, fails G6 until the numbers are registered again. An existing
registration is overwritten only with FORCE=1; without the file the gate fails.
usage: gate_g6_fixed.py <gates output file>"""
import sys, os, json, socket
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, ".."))
import numpy as np
from rc_compare import VERSION
fn = os.path.join(here, f"fixed_numbers_{VERSION}.json")
host = os.environ.get("GATE_HOST_LABEL") or socket.gethostname().split(".")[0]   # an anonymous label keeps host names out of the repository
nums = dict(l.split()[1:3] for l in open(sys.argv[1]) if l.startswith("NUM "))
if os.environ.get("REGISTER") == "1":
    if os.path.exists(fn) and os.environ.get("FORCE") != "1": print(f"GATE G6 FAIL: {os.path.basename(fn)} exists (FORCE=1 to overwrite)"); sys.exit(1)
    json.dump({"host": host, "numpy": np.__version__, "numbers": nums}, open(fn, "w"), indent=1, sort_keys=True)
    print(f"GATE G6 REGISTERED: {len(nums)} numbers on {host} -> {os.path.basename(fn)}"); sys.exit(0)
if not os.path.exists(fn): print(f"GATE G6 FAIL: no {os.path.basename(fn)} (register with REGISTER=1 after a fully passing run)"); sys.exit(1)
R = json.load(open(fn)); ref = R["numbers"]; exact = R["host"] == host and R["numpy"] == np.__version__
def same(a, b):
    if a == b: return True
    if exact or a is None or b is None: return False
    try: x, y = float(a), float(b); return abs(x - y) <= 1e-10 * max(abs(y), 1e-300)
    except ValueError: return False
bad = [k for k in ref if not same(nums.get(k), ref[k])] + [k for k in nums if k not in ref]
for k in bad[:10]: print(f"   {k}: {nums.get(k)} vs registered {ref.get(k)}")
mode = "bit for bit" if exact else f"relative 1e-10 (registered on {R['host']} numpy {R['numpy']}, here {host} numpy {np.__version__})"
print(f"GATE G6 {'PASS' if not bad else 'FAIL'}: {len(ref) - len(bad)}/{len(ref)} registered numbers identical, {mode}")
sys.exit(0 if not bad else 1)
