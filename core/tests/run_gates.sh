#!/bin/bash
# Gates of the orbital feature: builds ptgpu, sectored and wsample from core/cpp/gpu in a scratch directory and runs the three gate sets
# there: G0-G27 (gates_132.sh, 39 checks), G28-G30 (gates_dev20.sh), G31-G34 (gates_dev261.sh, protocol path).
# usage: run_gates.sh GPU [REF132_PTGPU] [ARCH]
#   env EIGEN (required): Eigen 3.4 include directory; ARCH: default sm_120.
#   REF132 (optional): a ptgpu binary of pathtube-dev1.3.2 for the text comparison G30; without it G30 is reported as SKIP.
# Exit 0 iff every gate passes. Needs one NVIDIA GPU, nvcc, g++, python3 and Linux tools (md5sum, /proc).
set -u; HERE=$(cd "$(dirname "$0")" && pwd); GPU=${1:?GPU id}; REF=${2:-${REF132:-}}; ARCH=${3:-${ARCH:-sm_120}}
B=$(mktemp -d); trap 'rm -rf "$B"' EXIT; mkdir -p $B/src; cp $HERE/../cpp/gpu/*.cu $HERE/../cpp/gpu/*.cuh $HERE/../cpp/gpu/*.h $HERE/../cpp/gpu/*.cpp $B/src/; cd $B
export PATH=/usr/local/cuda/bin:$PATH; EIGEN=${EIGEN:?set EIGEN to the Eigen 3.4 include directory}
SRC_MD5=$(cat $(ls src/*.cu src/*.cuh src/*.h src/*.cpp | LC_ALL=C sort) | md5sum | cut -d' ' -f1); echo "src md5 $SRC_MD5"
# compiler output goes to build.log (nvcc warnings carry random temporary names, which would break the text comparison of two gate runs)
{ g++ -O3 -std=c++17 -c src/frame_host.cpp -I"$EIGEN" -o frame_host.o &&
  nvcc -O3 -std=c++17 -arch=$ARCH --extended-lambda -DPT_SRC_MD5="\"$SRC_MD5\"" src/pathtube_gpu.cu frame_host.o -o ptgpu -lcublas &&
  nvcc -O3 -std=c++17 -arch=$ARCH src/exact_sector.cu -o sectored && nvcc -O3 -std=c++17 -arch=$ARCH src/wsample.cu -o wsample; } > build.log 2>&1 ||
  { tail -30 build.log; echo "FAIL build (EIGEN=$EIGEN)"; exit 1; }
echo "built ptgpu, sectored, wsample"
if [ -n "$REF" ]; then echo "ref 1.3.2 ptgpu md5 $(md5sum $REF | cut -c1-32)"; else echo "SKIP G30: no pathtube-dev1.3.2 reference binary (REF132)"; fi
bash $HERE/gates_132.sh $GPU; f1=$?
CUDA_VISIBLE_DEVICES=$GPU bash $HERE/gates_dev20.sh "$REF"; f2=$?
CUDA_VISIBLE_DEVICES=$GPU bash $HERE/gates_dev261.sh; f3=$?
[ $f1 -eq 0 ] && [ $f2 -eq 0 ] && [ $f3 -eq 0 ] && echo "ORBITAL FEATURE: ALL PASS" || echo "ORBITAL FEATURE: FAILED ($f1, $f2, $f3)"; exit $(( f1 || f2 || f3 ))
