#!/bin/bash
# Gates of the circuit reference (rc/ref), CPU: G0 static, G1 Google's inverse gates, G2 Google's published values, G3 untruncated paths
# and truncation points, G4 reduction at W = 0, G5 regression to stored values, G6 registered fixed numbers.
# usage: run_gates.sh <out file> [nproc]
# env: PYTHONPATH must give numpy 2.0.2 (G5 checks), GZIP = path of OTOC2_circuits.zip (Zenodo 15640503), QUIMB_PATH = directory of quimb (G3, G5),
#      REGISTER=1 (register the G6 numbers if G0-G5 pass; FORCE=1 to overwrite). exit code = number of failed gates
set -u; T=$(cd "$(dirname "$0")" && pwd); OUT=$(python3 -c "import os,sys;print(os.path.abspath(sys.argv[1]))" "${1:?usage: run_gates.sh <out file> [nproc]}"); NP=${2:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: > "$OUT"; fail=0
for g in g0_static g1_inverse "g2_published $NP" g3_exact g4_w0 "g5_regress $NP"; do
  set -- $g; t0=$(date +%s); n0=$(grep -c "^GATE" "$OUT")
  python3 "$T/gate_$1.py" ${2:-} >> "$OUT" 2>&1 || fail=$((fail+1))
  [ "$(grep -c "^GATE" "$OUT")" -gt "$n0" ] || { echo "GATE $1 CRASH (no verdict line; see traceback above)" >> "$OUT"; }
  echo "TIME $1 $(( $(date +%s) - t0 )) s" >> "$OUT"
done
if [ $fail -eq 0 ] && [ "${REGISTER:-0}" = 1 ]; then REGISTER=1 python3 "$T/gate_g6_fixed.py" "$OUT" >> "$OUT" 2>&1 || fail=$((fail+1))
else REGISTER=0 python3 "$T/gate_g6_fixed.py" "$OUT" >> "$OUT" 2>&1 || fail=$((fail+1)); fi
grep "^GATE" "$OUT"; echo "failed gates: $fail"; exit $fail
