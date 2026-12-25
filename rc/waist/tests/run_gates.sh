#!/bin/bash
# All gates of the worldline truncation (rc/trunc) and of the waist engine (rc/waist): python, one GPU.
# usage: run_gates.sh PYG GPU      PYG = python with numpy and cupy; GPU = device index
# env: GZIP = path of Google's OTOC2_circuits.zip (circuits of 18 to 36 qubits, required); GCACHE = cache directory of the 40- and 65-qubit circuits
#      (units/google_pickle.py), needed by R1 and by some lines of F8 and F10, which are counted as skips without it.
# output: tests/out_waist (at the top of the package): gates.log (raw), gates_check.txt (one line per check), gates_detail.txt (full precision).
# Words: rule A, B, D, F = the truncation rules of trunc21.py, wl21.py (B, D) and flip21.py (F); c4_exact = dense CPU reference in qubit space.
# Labels such as A9, A29, D14 in the output name the calculations from which the stored references were taken; B32 is a kept set of 32
# worldlines of the 65-qubit circuits (the base set of repro/65q_worldlines).
#   M1      mk_hgt.py regenerates hgt_gpu.py and hgt_dist.py byte for byte from hg_gpu.py and hg_dist3.py
#   T1      trunc21 gate (rule A, GPU dense state vector vs c4_exact), 18q W 14
#   T2      wl21 gate (rule D frozen fields vs c4_exact of the modified circuit), 18q W 14 seeds 5 and 6, 23q W 18 seed 5
#   T3      wl21 gate with signs indexed by gate (GSIGN=1); T3all: KADD=all restores every worldline and must give the original circuit
#   T4      flip21 gate GF1-GF3 (18q W 14); T4neg: NEG=1 (every base sign negated), GF2 exact and GF1 must differ from rule D
#   W1      hgt_test (CPU): staircase-cut chain against the dense circuit, 23q W 18
#   W2      tw22 gate TW1 (direct, dense frame circuit, engine exact chain) and TW2 (compressed, R 8), 23q W 18
#   W3      tw22 dgate TW3 (distributed engine, one rank, exact); W3prod production flags; W3chunk chunked path and TW4 (compressed)
#   W4      tw22 bgate (BigBlock against the original routines)
#   K1      kept-set rule on CPU (trunc/tests/test_select_kept.py): select_kept reproduces the set B32 from the stored 65q screens, planted
#           screens, screen configurations, waist seeds, KEPTFILE and resume-header refusals
#   T5      flip21 run KEPT (wl_gates.py T5): explicit residence set = default exactly, a swapped set recorded and cut as wl21 counts it,
#           rerun skips, other settings in the same file refused (exit 3)
#   W5      tw_dist_k.py F = 0 (exact chain) with KEPTFILE and NEG against flip21's direct state vector (wl_gates.py W5), 23q W 18;
#           resume after a kill in stage 3, refusals (exit 3); T5 and W5 start from an empty WORK/wl/<section>
#   F1      frontier rule on CPU (trunc/tests/test_frontier.py): shrink, convergence and cycle on stored 65q screens, synthetic steps, the
#           connectivity criterion on 18q, the cluster correction = its stored reference to 1e-12 on a 27q run
#   F4      frontier rule on GPU (trunc/tests/frontier_gpu_gates.py, 18q c128): in-process screens = wl21 run, a disconnected set gives
#           off = 0 to rounding, the in-process chain W14 -> W8 (sizes, stop reasons, must set kept) equals its stored reference
#   F8      two-family value on CPU (trunc/tests/test_dev25.py): frontier.iterate = the production selection loop on synthetic screens in five
#           cases; the chain = its stored trajectories on synthetic cycle and maxr steps; 100 stored selections replayed through iterate; the
#           16-toggle cut with 20 dropped; load_cce + cluster_correction + average_families on stored 40q W24 records = the stored value, rho
#           0.969 against the exact values (GCACHE; otherwise a counted skip); refusals
#   F9      per-circuit selection on GPU (trunc/tests/dev25_gpu_gates.py F9, 18q c128): frontier.py select = in-process iterate = the stored
#           reference on circuits 0-3; wl21 run CCE=1 accepts the selected set and its rule-D samples equal the in-process screen
#   B1      no-butterfly identity (dev25_gpu_gates.py B1): with the butterfly removed from the circuit before the approximation is built, C4 = 1
#           in the exact engine, the dense CPU reference, rule D and rule F (Z flips drawn); a sign mismatch between U_hi and U_hi^dag in the gate's
#           own echo breaks it in every case, and so does the wrong recipe (rule F built with the butterfly, X removed after)
#   F10     block linked-cluster value on CPU (trunc/tests/test_dev26.py): blocks.tile reproduces the stored tilings and cuts (10 cells), links from
#           wl21.worldline_links = an independent count (GCACHE), blocks.value = the stored first- and second-order values and their
#           correlations (GCACHE), exactness on synthetic independent and pair-interacting blocks, fallbacks (including a first-order
#           fallback with pairs), refusals; blocks_run.py plan on 18q and combine on synthetic records with their refusals; 66 checked
#           lines, or 47 plus 19 counted skips without GCACHE
#   G10     block commands on GPU (trunc/tests/dev26_gpu_gates.py, 18q c128): blocks_run.py plan, run (through wl21.py run) and
#           combine end to end against the dense c4_exact of the original circuit: second order exact for two linked blocks (the pair
#           runs every worldline), first order exact for one block, not for two unlinked ones; shared seeds between SIGNS 3 / SIGNS_PAIR 2
#           and SIGNS 2 runs; the driver's record = a direct wl21.py run; reruns skip, a partial record stops the run
#   R1      regression: flip21 run 65q W 33 circuit 0, sign seeds 1000-1001, against a stored record (needs GCACHE and >= 70 GiB free on GPU);
#           c4 and off_per_sample within 1e-11 (the last bits depend on the GPU model), removed and kept identical
# check_gates.py turns the log into pass/fail with margins; exit 0 iff it passes.
set -u -o pipefail; HERE=$(cd "$(dirname "$0")" && pwd); RC=$(cd "$HERE/../.." && pwd); PYG=${1:?python with cupy}; GPU=${2:?GPU index}
export PYTHONPATH=$RC/units:$RC/trunc:$RC/waist HGD=$RC/waist PT_UNITS=$RC/units GPU OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${GZIP:?GZIP (OTOC2_circuits.zip) not set}"; export GZIP
OUT=$(cd "$RC/.." && pwd)/tests/out_waist; mkdir -p $OUT; LOG=$OUT/gates.log; WORK=$OUT/work; rm -f $LOG; mkdir -p $WORK
sec() { echo "## $1" >> $LOG; }
run() { (cd $OUT && env "$@") >> $LOG 2>&1; echo "RC $?" >> $LOG; }
sec M1; T=$OUT/mk_$$; mkdir -p $T; run $PYG $RC/waist/mk_hgt.py $RC/waist $T
for f in hgt_gpu.py hgt_dist.py; do echo "M1 $f generated $($PYG -c "import hashlib,sys;print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest()[:8])" $T/$f 2>/dev/null || echo missing) committed $($PYG -c "import hashlib,sys;print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest()[:8])" $RC/waist/$f)" >> $LOG; done
sec T1; run $PYG $RC/trunc/trunc21.py gate 18 0 14
sec T2; run SEED=5 $PYG $RC/trunc/wl21.py gate 18 0 14; run SEED=6 $PYG $RC/trunc/wl21.py gate 18 0 14; run SEED=5 $PYG $RC/trunc/wl21.py gate 23 0 18
sec T3; run SEED=5 GSIGN=1 $PYG $RC/trunc/wl21.py gate 18 0 14; run SEED=6 GSIGN=1 KADD=6 $PYG $RC/trunc/wl21.py gate 23 0 18
sec T3all; run SEED=5 GSIGN=1 KADD=all $PYG $RC/trunc/wl21.py gate 18 0 14
sec T4; run SEED=5 FLIP=mf $PYG $RC/trunc/flip21.py gate 18 0 14
sec T4neg; run NEG=1 LAM=0 SEED=1000 $PYG $RC/trunc/flip21.py gate 23 0 14
sec W1; run $PYG $RC/waist/hgt_test.py 23 0 18 5
sec W2; run FUSE=5 ENGINE=hgt TCUT=18 SEED=5 F=0.2 $PYG $RC/waist/tw22.py gate 23 0 18
D="HG_RANK=0 HG_NRANK=1 HG_RUN=g$$ WORKROOT=$WORK TCUT=18 SEED=5"
sec W3; run $D W1F16=0 PHASE16=0 FUSE=0 W1SLICES=2 $PYG $RC/waist/tw22.py dgate 23 0 18
sec W3prod; run $D W1F16=1 PHASE16=1 FUSE=5 W1SLICES=3 TOL=2e-5 $PYG $RC/waist/tw22.py dgate 23 0 18
sec W3chunk; run $D HGT_CH=256 W1F16=1 PHASE16=1 FUSE=5 W1SLICES=3 TOL=2e-5 DG_F=0.2 $PYG $RC/waist/tw22.py dgate 23 0 18
sec W4; run $PYG $RC/waist/tw22.py bgate
sec K1; run $PYG $RC/trunc/tests/test_select_kept.py $RC
sec T5; run $PYG $HERE/wl_gates.py T5 $PYG $RC $WORK/wl
sec W5; run $PYG $HERE/wl_gates.py W5 $PYG $RC $WORK/wl
sec F1; run $PYG $RC/trunc/tests/test_frontier.py $RC
sec F4; run $PYG $RC/trunc/tests/frontier_gpu_gates.py $PYG $RC $WORK/wl
sec F8; run $PYG $RC/trunc/tests/test_dev25.py $RC
sec F9; run $PYG $RC/trunc/tests/dev25_gpu_gates.py F9 $PYG $RC $WORK/wl
sec B1; run $PYG $RC/trunc/tests/dev25_gpu_gates.py B1 $PYG $RC $WORK/wl
sec F10; run $PYG $RC/trunc/tests/test_dev26.py $RC
sec G10; run $PYG $RC/trunc/tests/dev26_gpu_gates.py $PYG $RC $WORK/wl
sec R1
FREE=$($PYG -c "import cupy as c,os;c.cuda.Device(int(os.environ['GPU'])).use();print(int(c.cuda.runtime.memGetInfo()[0]/2**30))" 2>/dev/null || echo 0)
if [ -z "${GCACHE:-}" ] || [ "$FREE" -lt 70 ]; then echo "SKIP R1 (GCACHE '${GCACHE:-unset}', free GPU memory ${FREE} GiB; needs both)" >> $LOG
else
  R1D=$OUT/r1_$$; mkdir -p $R1D; run GCACHE=$GCACHE DT=c64 NP=4 OUT=$R1D SIGNS=2 SEED0=1000 FLIP=mf LAM=0.0 LINKS=xz $PYG $RC/trunc/flip21.py run 65 33 0 1
  $PYG - $R1D/vals.jsonl $HERE/ref_r1_65q_w33_k0.json >> $LOG 2>&1 <<'PYEOF'
import json, sys
a = json.loads(open(sys.argv[1]).readline()); b = json.load(open(sys.argv[2]))
for f in ("c4", "off_per_sample"):
    if len(a[f]) != len(b[f]): print(f"R1 65q W33 k0 {f}: length {len(a[f])} vs record {len(b[f])}"); continue
    print(f"R1 65q W33 k0 {f}: max |diff| {max(abs(x - y) for x, y in zip(a[f], b[f])):.3e} over {len(b[f])} values")
for f in ("removed", "kept"): print(f"R1 65q W33 k0 {f}: identical {a[f] == b[f]}")
PYEOF
  echo "RC $?" >> $LOG
fi
$PYG $HERE/check_gates.py $LOG $OUT/gates_detail.txt | tee $OUT/gates_check.txt
