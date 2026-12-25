#!/usr/bin/env python3
"""Gate S7 of the sparse engine, GPU: 27 qubits, 3x3, m = 5%, circuit 0, branches 0 and 1, single precision, against the dense engine on
the same card, and the run twice for digit-by-digit repeatability on one card; S7b two ranks through ShmComm with the real driver. env GPU."""
import os, sys, subprocess, tempfile, numpy as np
from gu_common import check, amax, strings_of, done, load
os.environ.update(DTYPE="c64", FAST_FRAME="1", GPU_EIGH="256", CHUNK_AXES="0", SPARSE_BLOCK=str(1 << 22))
import cupy as xp; xp.cuda.Device(int(os.environ.get("GPU", "0"))).use()
import rho_unit_gpu as D, rho_unit_sparse as E
C = load(27, 0); strs = strings_of(C, 0, 1); m = int(0.05 * (1 << C["n"]))
d, dw = [], []
for s in strs: d.append(D.run_unit(xp, C, [s], m, "3x3")[0]); dw.append(D.LAST_DISCARD[0])
v, w, over = [], [], 0
for s in strs: v.append(E.run_unit(xp, C, [s], m, "3x3")[0]); w.append(E.LAST_DISCARD[0]); over += E.LAST_STATS[0]["over"]
v2, w2 = [], []
for s in strs: v2.append(E.run_unit(xp, C, [s], m, "3x3")[0]); w2.append(E.LAST_DISCARD[0])
print(f"  S7 sparse C4 {[f'{x:.10e}' for x in v]} w {[f'{x:.10e}' for x in w]}", flush=True)
check("S7 27q m = 5%: C4 within the floor of dense", amax(abs(np.array(v) - np.array(d))), 1e-3); check("S7 27q m = 5%: discarded weight", amax(abs(np.array(w) - np.array(dw))), 0.012)
check("S7 the same run twice on one card, C4", amax(abs(np.array(v) - np.array(v2))), 0.0); check("S7 the same run twice on one card, discarded weight", amax(abs(np.array(w) - np.array(w2))), 0.0); check("S7 over", over, 0)
# S7b two ranks through ShmComm on this card: the real driver, in a process of its own
g = os.environ.get("GPU", "0")
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, GPUS=f"{g},{g}", NSAMP="1", UNITS="3x3", PT_M=str(m), CIRC="0:1", OUT=tmp + "/out", SPARSE_SHM=tmp)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rho_sparse_branch.py"), "27"], env=env, check=True)
    rows = [l.split("\t") for l in open(tmp + "/out/values.tsv") if not l.startswith("#")]; print("  S7b rows", [r[:2] + r[4:6] + r[7:] for r in rows], flush=True)
    check("S7b two ranks on GPU: both branches written (missing)", abs(len(rows) - 2), 0); check("S7b two ranks: C4 against one rank", amax(abs(float(r[4]) - v[int(r[1])]) for r in rows), 1e-3)
    check("S7b two ranks: discarded weight against one rank", amax(abs(float(r[5]) - w[int(r[1])]) for r in rows), 0.01); check("S7b two ranks: over", sum(int(r[7]) for r in rows), 0)
done()
