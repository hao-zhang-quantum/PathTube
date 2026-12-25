#!/usr/bin/env python3
"""G0 (static): every source file has fewer than 500 lines, the driver imports cleanly and carries its version, and the circuit archive is
the published one (Zenodo 15640503, md5 40dbe884d45bfaba7802a90993c611eb). Records the md5 of the concatenated rc_*.py sources."""
import sys, os, glob, hashlib
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, ".."); sys.path.insert(0, root)
import rc_compare, rc_circuits
long = [f for f in glob.glob(os.path.join(root, "*.py")) + glob.glob(os.path.join(here, "*.py")) if sum(1 for _ in open(f)) >= 500]
zmd5 = hashlib.md5(open(rc_circuits.ZIP, "rb").read()).hexdigest()
print(f"NUM G0_version {rc_compare.VERSION}"); print(f"NUM G0_src_md5 {rc_compare.src_md5()}"); print(f"NUM G0_zip_md5 {zmd5}")
ok = not long and zmd5 == "40dbe884d45bfaba7802a90993c611eb"
print(f"GATE G0 {'PASS' if ok else 'FAIL'}: {rc_compare.VERSION}, files >= 500 lines: {long or 'none'}, circuit zip md5 {zmd5[:8]}")
sys.exit(0 if ok else 1)
