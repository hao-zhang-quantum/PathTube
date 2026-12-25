#!/bin/bash
# The fast 65-qubit run: W = 33 kept worldlines, 4 sign tables, 50 circuits x 4 x 3 = 600 values, one GPU per value.
# Measured on A100 80 GB: 14 s per value, 2.8 GPU-hours in total. One process per GPU; rerun the same command to resume.
# required env:  PY (python with numpy and cupy), GCACHE (fetch_data.sh), OUT (output directory)
# optional env:  NGPU (4), NODE_ID / NNODES (0 / 1), CIRC (0:50), SEEDS (1000:1004), KEPT
# usage:  bash run_fast.sh        then        $PY readout.py $OUT --expect 0.9096 --compare reference/w33_fast_values.tsv
set -u
HERE=$(cd "$(dirname "$0")" && pwd); RC=$(cd "$HERE/../../rc" && pwd)
: "${PY:?set PY to a python with numpy and cupy}"; : "${GCACHE:?set GCACHE (see fetch_data.sh)}"; : "${OUT:?set OUT, the output directory}"
NGPU=${NGPU:-4}; NNODES=${NNODES:-1}; NODE_ID=${NODE_ID:-0}; CIRC=${CIRC:-0:50}; SEEDS=${SEEDS:-1000:1004}
KEPT=${KEPT:-9,10,16,17,18,19,20,21,22,26,27,28,29,30,31,36,37,38,39,45,46,47,48,49,53,54,55,56,57,59,60,61,64}   # B32 and worldline 18
export GCACHE PYTHONPATH=$RC/units:$RC/trunc:$RC/waist OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
IFS=, read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}"
pids=""
for ((g = 0; g < NGPU; g++)); do
  w=$((NODE_ID * NGPU + g)); mkdir -p "$OUT/n$w"
  CUDA_VISIBLE_DEVICES=${DEVS[$g]:-$g} "$PY" "$RC/trunc/wl_fast.py" run --kept "$KEPT" --circuits "$CIRC" --seeds "$SEEDS" \
    --part $w/$((NGPU * NNODES)) --out "$OUT/n$w" >> "$OUT/n$w/log.txt" 2>&1 & pids="$pids $!"
done
rc=0; for p in $pids; do wait "$p" || rc=$?; done
[ $rc -eq 0 ] && echo "done: values in $OUT/n*/values_U.tsv" || { echo "a process stopped (see $OUT/n*/log.txt); run the same command again to continue"; exit $rc; }
