#!/bin/bash
# Gates of the CUDA plaquette engine (mp/gpu). usage: EIGEN=/path/to/eigen3 mp/gpu/tests/run_gates.sh GPU [python_with_numpy_scipy]
#  build   mpgpu (../build.sh, ARCH default sm_120); prints the source md5
#  M2      CUDA vs the Python sparse reference (mp2_engine) from a generic 4x4 state, 3 steps K = 1000 midcap 2K: 1 - |<py|gpu>| < 1e-10;
#          n_d and M_s from the node rdms of the dumps (tools/measure_ms.py) = dense values to 1e-12 (M_s must be able to see an up/down swap)
#  M4      fixed output: 5x5 U=8 K=1e5, step 1 (singlet initial state, ROT_TAU 1e-3): the dump md5 must equal the values recorded with the
#          binaries of the published runs, for MERGE_PARTS=1 and 4 (the hex labels in the printed lines name those builds). Recorded on
#          ARCH=sm_120 with CUDA 13.2. Another GPU rounds differently and gives other md5s: there a different md5 prints SKIP, not FAIL
#  M3      MERGE_PARTS=4 against =1 on the same step: identical kept keys, max |amplitude difference| < 1e-12 on sm_120, < 1e-11 on
#          other GPUs (measured 2.8e-12 on an A100)
#  M5      resume: 4x4 U=8 K=2e4, Neel state with a corner hole, 10 steps with dumps every 2; INIT=dump: from step 4 to step 10 must re-dump
#          step 4 and write steps 6, 8, 10 bitwise equal to the uninterrupted run, with the same kept and lost columns and 1-Z2 to 1e-5
#          relative (the seed is the printed 6-digit value); a dump read under another node layout must be refused, and so must a resume
#          whose first dump would overwrite an existing file. Not covered (the dump does not record them): a partition with the same
#          node and block layout but other site lists, other U, K, dt, ROT_TAU, MERGE_PARTS; resume scripts copy them from the original
# exit 0 iff all pass
set -u -o pipefail; cd "$(dirname "$0")"; GPU=${1:?GPU id}; PY=${2:-python3}; fail=0; export CUDA_VISIBLE_DEVICES=$GPU
( cd .. && bash build.sh 2>&1 | grep -E "src md5|built|error" ) || { echo "FAIL build"; exit 1; }
BIN=$(cd .. && pwd)/mpgpu   # the binary md5 is not printed: nvcc output differs run to run (dumps do not: M4); src md5 identifies the build
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
echo "== M2 CUDA vs Python reference (generic 4x4 state)"
$PY gate_m2_cuda_vs_python.py prep $D 3000 1000 2000 11 | tail -3
PART="0,1,4,5;2,3,6,7;8,9,12,13;10,11,14,15" INIT=file:$D/init.bin DUMP_EVERY=1 DUMP_PREFIX=$D/g $BIN 4 4 8 1000 2 0.06 0.02 | grep -c "^step" >/dev/null
$PY gate_m2_cuda_vs_python.py compare $D $D/g || fail=1
echo "== M4 provenance (5x5 U=8 K=1e5 step 1) and M3 MERGE_PARTS"
P5="3,4,8,9;10,11,15,16;12,13,17,18;14,19,23,24;1,2,7;0,5,6;20,21,22"; DM=1-2,3-4,5-6,8-9,10-11,12-13,14-19,15-16,17-18,20-21,23-24
for P in 1 4; do MERGE_PARTS=$P ROT_TAU=1e-3 PART="$P5" DIMERS=$DM VBS_UP=0 DUMP_EVERY=1 DUMP_PREFIX=$D/p$P $BIN 5 5 8 100000 2 0.02 0.02 >/dev/null || fail=1; done
chk() { local got; got=$(md5sum $1 | cut -c1-32); if [ "$got" = "$2" ]; then echo "PASS $3 md5 $got"; else echo "FAIL $3 md5 $got want $2"; fail=1; fi; }
rec() { local got; got=$(md5sum $1 | cut -c1-32)      # recorded on sm_120: elsewhere another md5 is no verdict
  if [ "$got" != "$2" ] && [ "${ARCH:-sm_120}" != sm_120 ]; then echo "SKIP $3 md5 $got (recorded on sm_120, this is $ARCH)"; else chk "$@"; fi; }
rec $D/p1_s0001.bin e3f779dab8fa1a16651476e1ff58b964 "M4 MERGE_PARTS=1 dump = recorded reference"
rec $D/p4_s0001.bin 0e6fb7b53c312e050a138cc2cf8268a7 "M4 MERGE_PARTS=4 dump = recorded reference"
ARCH=${ARCH:-sm_120} $PY - $D <<'PY' || fail=1
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "ref")); from mpgpu_read import read_dump
k1, a1, _ = read_dump(sys.argv[1] + "/p1_s0001.bin"); k4, a4, _ = read_dump(sys.argv[1] + "/p4_s0001.bin")
tol = 1e-12 if os.environ.get("ARCH", "sm_120") == "sm_120" else 1e-11
same = np.array_equal(k1, k4); d = float(np.abs(a1 - a4).max()) if same else float("inf")
print(f"{'PASS' if same and d < tol else 'FAIL'} M3 MERGE_PARTS=4 vs 1: same keys {same}, max |da| {d:.2e} (margin {tol - d:.2e})"); sys.exit(0 if same and d < tol else 1)
PY
echo "== M5 resume from a dump"
P4="0,1,4,5;2,3,6,7;8,9,12,13;10,11,14,15"; CORNER="VBS_UP=0,2,5,7,8,10,13 VBS_DN=1,3,4,6,9,11,12,14 DIMERS="
env $CORNER ROT_TAU=1e-3 MERGE_PARTS=1 PART="$P4" DUMP_EVERY=2 DUMP_PREFIX=$D/ra $BIN 4 4 8 20000 2 0.2 0.02 > $D/ra.out || fail=1
Z4=$(awk '$1 == "step" && $2 == 4 {print $10}' $D/ra.out)
env $CORNER ROT_TAU=1e-3 MERGE_PARTS=1 PART="$P4" DUMP_EVERY=2 DUMP_PREFIX=$D/rb INIT=dump:$D/ra_s0004.bin START_STEP=4 START_1MZ2=$Z4 \
    $BIN 4 4 8 20000 2 0.2 0.02 > $D/rb.out || fail=1
for st in 0004 0006 0008 0010; do chk $D/rb_s$st.bin "$(md5sum $D/ra_s$st.bin | cut -c1-32)" "M5 resumed dump s$st = uninterrupted"; done
a=$(awk '$1 == "step" && $2 > 4 {print $2, $6, $8}' $D/ra.out); b=$(awk '$1 == "step" {print $2, $6, $8}' $D/rb.out)
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "PASS M5 kept and lost columns, steps 5-10"; else echo "FAIL M5 kept/lost columns differ"; fail=1; fi
paste <(awk '$1 == "step" && $2 > 4 {print $10}' $D/ra.out) <(awk '$1 == "step" {print $10}' $D/rb.out) | awk '
  {d = $1 - $2; if (d < 0) d = -d; r = (d == 0) ? 0 : d / ($1 > 0 ? $1 : 1e-300); if (r > m) m = r; n++} END {ok = (n == 6 && m < 1e-5); printf "%s M5 1-Z2 continued: %d steps, max rel diff %.1e\n", ok ? "PASS" : "FAIL", n, m; exit !ok}' || fail=1
if env $CORNER PART="0,1,4,5;2,3,6,7;8,9,12,13;10,11,14;15" DUMP_PREFIX=$D/rc INIT=dump:$D/ra_s0004.bin START_STEP=4 START_1MZ2=$Z4 \
    $BIN 4 4 8 20000 2 0.2 0.02 > /dev/null 2> $D/rc.err || ! grep -q "nodes in the file" $D/rc.err; then
    echo "FAIL M5 a dump of another node layout was not refused as such: $(head -1 $D/rc.err)"; fail=1
else echo "PASS M5 refuses another node layout: $(head -1 $D/rc.err)"; fi
if env $CORNER PART="$P4" DUMP_PREFIX=$D/ra INIT=dump:$D/ra_s0004.bin START_STEP=4 START_1MZ2=$Z4 $BIN 4 4 8 20000 2 0.2 0.02 > /dev/null 2> $D/rd.err \
    || ! grep -q "never overwritten" $D/rd.err || [ "$(md5sum < $D/ra_s0004.bin)" != "$(md5sum < $D/rb_s0004.bin)" ]; then
    echo "FAIL M5 resume onto the source prefix was not refused, or the source dump changed"; fail=1
else echo "PASS M5 refuses to overwrite an existing dump; source unchanged"; fi
exit $fail
