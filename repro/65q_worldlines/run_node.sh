#!/bin/bash
# One node of a 65-qubit worldline run: NGPU ranks (one GPU each) compute one value at a time together; the circuits are split over
# NNODES nodes (node j takes circuits a+j, a+j+NNODES, ...). Values are appended to OUT/n<NODE_ID>/values_U.tsv; rerunning the same
# command resumes (finished values are skipped, an interrupted value continues from the engine's stage files in WORKROOT).
#
# required env:  PY (python with numpy and cupy), GCACHE (fetch_data.sh), OUT (output directory), WORKROOT (fast scratch, large)
# optional env:  NGPU (4; the published run used 4 GPUs per value), NODE_ID / NNODES (default SLURM_NODEID / SLURM_NNODES, else 0 / 1),
#                every setting of config.env (W, KEPT, TCUT, F, SIGNS, CIRC, ...), XP (cupy; numpy for a CPU test)
# usage:  bash run_node.sh                                       one machine
#         srun --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=<cores per node> --cpu-bind=none bash run_node.sh   (several nodes; see slurm_example.sh)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); RC=$(cd "$HERE/../../rc" && pwd)
. "$HERE/config.env"
: "${PY:?set PY to a python with numpy and cupy}"; : "${GCACHE:?set GCACHE (see fetch_data.sh)}"
: "${OUT:?set OUT, the output directory}"; : "${WORKROOT:?set WORKROOT, a scratch directory with room for the waist samples}"
# node split from Slurm only inside an srun step (SLURM_STEP_NUM_NODES); a plain shell inside an allocation counts as one node
NGPU=${NGPU:-4}; NNODES=${NNODES:-${SLURM_STEP_NUM_NODES:-1}}; NODE_ID=${NODE_ID:-${SLURM_STEP_NUM_NODES:+${SLURM_NODEID:-0}}}; NODE_ID=${NODE_ID:-0}; XP=${XP:-cupy}
[ "$NGPU" != 4 ] && echo "note: NGPU = $NGPU; the published run used 4 ranks per value (header NR=4) and the memory model of plan_cut.py is calibrated there"
[ -n "${GZIP:-}" ] && export GZIP                              # only for the 18-36 qubit circuits (CPU tests)
export GCACHE PYTHONPATH=$RC/units:$RC/trunc:$RC/waist HGD=$RC/waist PT_UNITS=$RC/units XP
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} NUMPY_MADVISE_HUGEPAGE=0

if [ "$N" = 65 ] && { [ "$TCUT" = auto ] || [ -z "${KEPT:-}" ] || [ "$F" = auto ]; }; then  # kept set, cut layer and equal-noise F
  PLAN=$("$PY" "$HERE/plan_cut.py" --W "$W" ${KEPT:+--kept "$KEPT"} --tmax "$TCUT_MAX" --mem "$GPU_MEM_GB" --env) || exit 2
  eval "$(echo "$PLAN" | grep -E '^(KEPT_PLAN|TCUT_PLAN|F_EQUAL)=[0-9.,]*$')"
  [ "$TCUT" = auto ] && { [ -n "${TCUT_PLAN:-}" ] || { echo "no cut layer fits GPU_MEM_GB = $GPU_MEM_GB; set TCUT yourself"; exit 2; }; TCUT=$TCUT_PLAN; }
  [ "$F" = auto ] && F=$F_EQUAL; KEPT=$KEPT_PLAN
fi
if [ -n "${KEPT:-}" ]; then W=$(echo "$KEPT" | tr , "\n" | grep -c .)                       # W follows an explicit kept set
fi
[ "$TCUT" = auto ] && { echo "set TCUT for N = $N (the planner covers the 65-qubit circuits)"; exit 2; }
[ "$F" = auto ] && { echo "set F for N = $N"; exit 2; }

a=${CIRC%:*}; b=${CIRC#*:}; CLIST=""; for ((k = a + NODE_ID; k < b; k += NNODES)); do CLIST="$CLIST $k"; done
[ -z "$CLIST" ] && { echo "node $NODE_ID of $NNODES: no circuit in $CIRC"; exit 0; }
export N W KEPT=${KEPT:-} TCUT F R SIGNS SEED0 NSAMP GSIGN DTYPE ESEED W1F16 PHASE16 W1SLICES FUSE HG_GROW
export NEG KEPTFILE ESEED_MODE HG_XSYM HG_FTAU SEL HGT_CH
export CIRC CLIST OUT=$OUT/n$NODE_ID HG_RUNTAG=n$NODE_ID WORKROOT RUNID=${RUNID:-$(date +%s)}-n$NODE_ID
mkdir -p "$OUT" "$WORKROOT" "$OUT/logs"
echo "=== node $NODE_ID of $NNODES, $NGPU ranks, $(date); N $N W $W TCUT $TCUT F $F SIGNS $SIGNS from $SEED0, NSAMP $NSAMP; circuits$CLIST"
echo "    kept ${KEPT:-default}; engine md5 $(cd "$RC/waist" && md5sum tw_dist_k.py twd_meta.py hgt_dist.py hgt.py 2>/dev/null | cut -c1-8 | tr '\n' ' ')"

IFS=, read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))}"
pids=""
for ((r = 0; r < NGPU; r++)); do
  HG_RANK=$r HG_NRANK=$NGPU DEV=${DEVS[$r]:-$r} bash "$HERE/rank.sh" & pids="$pids $!"
done
rc=0; for p in $pids; do wait "$p" || rc=$?; done
n=$(grep -vc '^#' "$OUT/values_U.tsv" 2>/dev/null); n=${n:-0}; want=$(( $(echo $CLIST | wc -w) * SIGNS * (NSAMP + 1) ))
echo "=== node $NODE_ID end $(date): $n of $want values"
[ "$n" -ge "$want" ] && echo "@@DONE@@ node $NODE_ID" || { echo "@@PARTIAL@@ node $NODE_ID (rerun the same command to continue)"; [ "$rc" = 0 ] && rc=1; exit $rc; }
