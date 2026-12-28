#!/bin/bash
# Gate: every trim keeps the right entries when it keeps more than 2^27 = 134217728 of them (default build). Fails on the versions before
# keep_top_gpu when built with CCCL 3.1.0 to 3.3.3 (CUDA 13.2 has 3.2.0). A refusal (exit 2) or a detected bad list (exit 4) is a failure too.
# usage: EIGEN=/path/to/eigen3 [ARCH=sm_120] [NVCCFLAGS=...] gate_list_limit.sh [CORE_CPP_GPU_DIR]    needs one GPU with 24 GB free
set -u; HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "${1:-$HERE/../cpp/gpu}" && pwd); ARCH=${ARCH:-sm_120}; EIGEN=${EIGEN:?set EIGEN to the Eigen 3.4 include directory}
B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
g++ -O3 -std=c++17 -c $SRC/frame_host.cpp -I"$EIGEN" -o $B/frame_host.o &&
nvcc -O3 -std=c++17 -arch=$ARCH --extended-lambda -I$SRC $HERE/gate_list_limit.cu $B/frame_host.o -o $B/t -lcublas ${NVCCFLAGS:-} > $B/log 2>&1 || { grep -i error $B/log | head; echo "FAIL build"; exit 1; }
f=0; for c in amp grow oclosed bfam common; do o=$($B/t $c 2>&1); r=$?
  echo "$o"; [ $r = 0 ] || { echo "  -> $c failed (exit $r)"; f=1; }; done
[ $f = 0 ] && echo "LIST LIMIT: ALL PASS" || echo "LIST LIMIT: FAILED"; exit $f
