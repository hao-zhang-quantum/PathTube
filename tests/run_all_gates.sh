#!/bin/bash
# All tests of the package. usage: tests/run_all_gates.sh GPU_A GPU_B     (GPU_A: core; GPU_B: mp and rc; they may be the same)
#   orbital         core/tests/run_gates.sh        the orbital engine: exact limits, truncated regressions, selection, protocols
#   orbital_lists   core/tests/gate_list_limit.sh  the same engine with more than 2^27 configurations (24 GB on GPU_A)
#   plaquette_ref   mp/ref/tests/run_gates.sh      the plaquette Python reference (CPU)
#   plaquette_gpu   mp/gpu/tests/run_gates.sh      the plaquette CUDA engine against the reference; resuming from a snapshot
#   circuit_ref     rc/ref/tests/run_gates.sh      the circuit reference: circuits, published values, fixed numbers (CPU)
#   circuit_units   rc/units/tests/run_gates.sh    the qubit-unit engines, dense and sparse
#   circuit_waist   rc/waist/tests/run_gates.sh    kept worldlines and the two-copy engine
#   circuit_fast    rc/trunc/tests/test_wl_fast.py the fast direct engine (CPU)
#   lightcone       lc/tests/run_gates.sh          the light-cone cluster expansion (CPU)
# The header of each script says what its tests check.
# Environment (no defaults; the script names what is missing before it starts):
#   EIGEN      Eigen 3.4 include directory (both CUDA builds)
#   GZIP       Google's OTOC2_circuits.zip (Zenodo 15640503)
#   PYLIBS     directory giving numpy 2.0.2 and quimb on PYTHONPATH for the CPU tests (the recorded circuit numbers need numpy 2.0.2)
#   PYG        a python with cupy
#   GCACHE     optional: the 40- and 65-qubit circuits as JSON (rc/units/google_pickle.py). Without it circuit_fast, R1 and F8c are skipped;
#              R1 also needs 70 GiB free on GPU_B
#   REF132     optional: a ptgpu binary of pathtube-dev1.3.2, for the identity test G30, skipped without it
#   PYC (python3), ARCH (sm_120), CUDA_PATH (/usr/local/cuda), CUPY_CACHE_DIR, GATE_HOST_LABEL (host label of the fixed numbers)
# Exit 0 if every part passes; skipped tests are named in the last line.
set -u; ROOT=$(cd "$(dirname "$0")/.." && pwd); VERSION=$(cat "$ROOT/VERSION"); GA=${1:?GPU for the orbital feature}; GB=${2:?GPU for plaquette/circuit}
if git -C $ROOT rev-parse --git-dir >/dev/null 2>&1; then GV="git $(git -C $ROOT rev-parse --short HEAD)$([ -z "$(git -C $ROOT status --porcelain)" ] || echo +dirty)"
else GV="tree $(cd $ROOT && find . -type f ! -path './tests/out_*' ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path './mp/gpu/mpgpu' | LC_ALL=C sort | xargs md5sum | md5sum | cut -c1-12) (not a git checkout)"; fi
echo "# PathTube $VERSION  $GV"
PYC=${PYC:-python3}; PYG=${PYG:-}; PYLIBS=${PYLIBS:-}; export EIGEN=${EIGEN:-} GZIP=${GZIP:-} ARCH=${ARCH:-sm_120} REF132=${REF132:-}
export CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}; [ -n "${CUPY_CACHE_DIR:-}" ] && export CUPY_CACHE_DIR
pre=0; for x in "EIGEN (Eigen 3.4 include dir):$EIGEN/Eigen" "GZIP (OTOC2_circuits.zip):$GZIP" "PYG (python with cupy):$PYG" "PYLIBS (numpy 2.0.2 + quimb):$PYLIBS"; do   # preflight
  v=${x#*:}; { [ -n "${v%/Eigen}" ] && [ -e "$v" ]; } || { echo "FAIL preflight: ${x%%:*} not set or not found ('$v')"; pre=1; }; done
[ -z "$REF132" ] || [ -x "$REF132" ] || { echo "FAIL preflight: REF132 set but not executable ('$REF132')"; pre=1; }; [ $pre -eq 0 ] || exit 8
[ -n "$REF132" ] || echo "# note: REF132 not set, G30 (identity with the pathtube-dev1.3.2 binary) will be skipped"
[ "$ARCH" = sm_120 ] || echo "# note: ARCH=$ARCH; the M4 provenance md5s were recorded on sm_120 (RTX PRO 6000 Blackwell, CUDA 13.2) and are expected to differ elsewhere"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # single-thread BLAS: bitwise-reproducible CPU gates
r=(); run() { local n=$1; shift; echo; echo "########## $n"; local t0=$SECONDS; "$@"; local c=$?; r+=("$n=$c"); echo "TIME $n $((SECONDS - t0)) s (exit $c)"; }
run orbital            bash $ROOT/core/tests/run_gates.sh $GA "$REF132" $ARCH
run orbital_lists      env CUDA_VISIBLE_DEVICES=$GA PATH="$CUDA_PATH/bin:$PATH" bash $ROOT/core/tests/gate_list_limit.sh
run plaquette_ref      env PYTHONPATH=$PYLIBS bash $ROOT/mp/ref/tests/run_gates.sh
run plaquette_gpu      env PYTHONPATH=$PYLIBS bash $ROOT/mp/gpu/tests/run_gates.sh $GB $PYC
run circuit_ref        env PYTHONPATH=$PYLIBS QUIMB_PATH=$PYLIBS bash $ROOT/rc/ref/tests/run_gates.sh $ROOT/tests/out_circuit_ref.txt 8
run circuit_units      env PYTHONPATH=$PYLIBS bash $ROOT/rc/units/tests/run_gates.sh $PYC $PYG $GB
run circuit_waist      env -u PYTHONPATH GCACHE=${GCACHE:-} bash $ROOT/rc/waist/tests/run_gates.sh $PYG $GB
if [ -n "${GCACHE:-}" ]; then run circuit_fast env GCACHE=$GCACHE PYTHONPATH=$PYLIBS:$ROOT/rc/units:$ROOT/rc/trunc:$ROOT/rc/waist $PYC $ROOT/rc/trunc/tests/test_wl_fast.py; fi
run lightcone          env PYTHONPATH=$PYLIBS bash $ROOT/lc/tests/run_gates.sh $PYC $ROOT/tests/out_lc.txt
WSKIP=$(grep '^SKIP' $ROOT/tests/out_waist/gates_check.txt 2>/dev/null | awk '{print $2}' | sort -u | tr '\n' ' ')
LSKIP=$(grep '^SKIP' $ROOT/tests/out_lc.txt 2>/dev/null | awk '{print $2}' | tr -d ':' | sort -u | tr '\n' ' ')
echo; echo "########## summary: ${r[*]}"; for x in "${r[@]}"; do [ "${x#*=}" = 0 ] || { echo "PATHTUBE GATES FAILED"; exit 1; }; done
SK=""; [ -n "$REF132" ] || SK="G30"; [ -n "${GCACHE:-}" ] || SK="$SK circuit_fast"; [ -z "$WSKIP" ] || SK="$SK ${WSKIP% }"; [ -z "$LSKIP" ] || SK="$SK ${LSKIP% }"
if [ -n "$SK" ]; then echo "PATHTUBE GATES PASS WITH SKIPS ($SK)"; else echo "PATHTUBE ALL GATES PASS"; fi
