#!/bin/bash
# Gates 1 to 5 of the plaquette Python reference (CPU). usage: mp/ref/tests/run_gates.sh   (python3 with numpy and scipy on PATH)
#   gate_signs.py    gate 1     fermion signs of every hop, against independent site-ordered operators
#   gate_ops.py U    gates 2-4  basis maps, H identity, integrator order, observables
#   gate_twopass.py  gate 5     adjoint step and two-pass selection
# sw_common.py is the independent 3x4 exact reference. Prints PASS / FAIL lines; exit code = number of failed gate scripts.
cd "$(dirname "$0")"; fail=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # single-thread BLAS: bitwise-reproducible gates
run() { echo "== $*"; "$@" || fail=$((fail + 1)); }
run python3 gate_signs.py
run python3 gate_ops.py 8
run python3 gate_ops.py 4
run python3 gate_twopass.py
echo "gates failed: $fail"; exit $fail
