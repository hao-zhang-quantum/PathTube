#!/bin/bash
# PathTube-LC gates, CPU only, about a minute. usage: lc/tests/run_gates.sh [PYTHON] [OUT]
#   G-LC1-3  gate_u0.py       U = 0 free-fermion windows: telescoping to the exact target, <= 4x4 order = the site-based sum, classes
#   G-LC4    gate_readers.py  readers and refusals on hand-written files
#   G-LC5-6  gate_exact.py    the exact window solver (compiled with CXX, default g++) and the magnetization curves of the paper
# PYTHON needs numpy and scipy (default python3). All output goes to OUT (default tests/out_lc.txt) and is printed at the end; no
# timings or paths, so two runs give the same text. Exit code = number of failed gate scripts.
set -u; T=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$T/../.." && pwd); PY=${1:-python3}; OUT=${2:-$ROOT/tests/out_lc.txt}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1   # single-thread BLAS, no bytecode files
: > "$OUT"; fail=0
for g in gate_u0 gate_readers gate_exact; do
  echo "== $g" >> "$OUT"
  "$PY" "$T/$g.py" >> "$OUT" 2>&1 || { fail=$((fail + 1)); echo "FAILED $g" >> "$OUT"; }
done
echo "gate scripts failed: $fail" >> "$OUT"; cat "$OUT"; exit $fail
