#!/usr/bin/env python3
"""Gate U7 of the dense qubit-unit engine on a GPU (needs cupy and a free GPU; env GZIP, GPU, default 0).
U7a rho_unit_gpu.run_unit on the GPU, complex128: C4 and off-diag of 18q circuits 0-3 for 2x2+0,1 at m = 10486 and 131072 equal the
    stored CPU values (ref_u_18q_plaq.tsv) to 1e-12.
U7b DTYPE = c64 against c128 on circuit 0 (21 branches), 2x2+0,1 at m = 2^n - 1 (every rotation runs, the cut removes almost nothing):
    max |C4 difference| <= 1e-6, the precision of the c64 state (frames, rdm and readout stay c128).
U7c c64 + CHUNK_AXES = 2 (the 31-qubit setting) against c128 unchunked, same: <= 1e-6.
    Printed, not gated: c64 and c64 + CHUNK_AXES = 2 against c128 at m = 131072, off-diag, circuits 0-3: the rounding-order floor of the
    method at 18 qubits, 50 % (near-tie flips at the cut)."""
import os, numpy as np
from gu_common import check, strings_of, ref_rows, done, load, amax
import cupy as cp
cp.cuda.Device(int(os.environ.get("GPU", "0"))).use()
import rho_unit_gpu as G
REF = ref_rows(); d128 = 0.0; d64 = 0.0; d64c = 0.0
for k in range(4):
    C = load(18, k); st = strings_of(C, k, 20)
    for m in (10486, 131072):
        os.environ["DTYPE"] = "c128"; v = G.run_unit(cp, C, st, m, "2x2+0,1"); c4, off = v[0], v[0] - float(np.mean(v[1:]))
        d128 = amax(d128, abs(c4 - float(REF[k][f"C4_uplaq_{m}"])), abs(off - float(REF[k][f"off_uplaq_{m}"])))
        if m == 131072:
            os.environ["DTYPE"] = "c64"; w = G.run_unit(cp, C, st, m, "2x2+0,1"); d64 = amax(d64, abs((w[0] - float(np.mean(w[1:]))) - off))
            os.environ["CHUNK_AXES"] = "2"; w = G.run_unit(cp, C, st, m, "2x2+0,1"); d64c = amax(d64c, abs((w[0] - float(np.mean(w[1:]))) - off))
            os.environ["CHUNK_AXES"] = "0"
os.environ["DTYPE"] = "c128"
check("U7a GPU c128 = CPU production (18q circuits 0-3, 2x2+0,1, m = 10486 / 131072)", d128, 1e-12)
print(f"     U7 floor (not gated): off-diag at m = 131072, circuits 0-3: c64 vs c128 {d64:.3e}, c64 + CHUNK_AXES=2 vs c128 {d64c:.3e}", flush=True)
C = load(18, 0); st = strings_of(C, 0, 20); N = (1 << 18) - 1
def run(dt, ch):
    os.environ["DTYPE"], os.environ["CHUNK_AXES"] = dt, ch; v = G.run_unit(cp, C, st, N, "2x2+0,1"); os.environ["DTYPE"], os.environ["CHUNK_AXES"] = "c128", "0"; return v
ref = run("c128", "0")
check("U7b GPU c64 vs c128, circuit 0 all branches, m = 2^n - 1", amax(abs(a - b) for a, b in zip(run("c64", "0"), ref)), 1e-6)
check("U7c GPU c64 + CHUNK_AXES=2 (31q setting) vs c128, same", amax(abs(a - b) for a, b in zip(run("c64", "2"), ref)), 1e-6)
done()
