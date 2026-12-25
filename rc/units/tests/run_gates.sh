#!/bin/bash
# Gates of the qubit-unit engines (rc/units): CPU gates U1-U6 (dense) and S1-S6, S8, S9 (sparse); GPU gates U7, S7, E1-E3 when a python with cupy is given.
# env: GZIP (OTOC2_circuits.zip), PYTHONPATH with numpy for the CPU gates (cleared for the GPU python)
# usage: run_gates.sh [python_cpu] [python_gpu] [gpu]   exit 0 iff every gate that ran passes
set -u -o pipefail; cd "$(dirname "$0")"; PYC=${1:-python3}; PYG=${2:-}; GPU=${3:-0}; fail=0
echo "== rc/units CPU gates ($PYC)"; $PYC gate_u_cpu.py 2>&1 | grep -v "^  w0" || fail=1
echo "== rc/units sparse CPU gates ($PYC)"; $PYC gate_s_cpu.py || fail=1
if [ -n "$PYG" ]; then echo "== rc/units GPU gate ($PYG, GPU $GPU)"; env -u PYTHONPATH GPU=$GPU $PYG gate_u_gpu.py || fail=1; env -u PYTHONPATH GPU=$GPU $PYG gate_s_gpu.py || fail=1; env -u PYTHONPATH GPU=$GPU $PYG gate_e_gpu.py || fail=1; else echo "SKIP U7, S7, E1-E3 (no GPU python given)"; fi
exit $fail
