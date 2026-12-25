#!/bin/bash
# Performance of the engines on one GPU. usage: tests/benchmark.sh GPU     (environment as in run_all_gates.sh)
# One representative production-shaped run per feature, one at a time on one GPU; per run: wall (s), host peak RSS (GB, /usr/bin/time),
# GPU peak memory (GB, nvidia-smi memory.used polled every 2 s while the run lives, minus the idle reading), and the engine's own timing lines.
#   orbital    ptgpu Neel 4x4 U=8 hole at the centre, m = 131072, T = 1.2 
#   plaquette  mpgpu 4x4 U=8 device singlet protocol, K = 1e5 midcap 2K, ROT_TAU 1e-3 , 10 steps (s/step from the engine's step lines)
#   circuit    rho_unit_gpu 23q 3x3 m = 30% c128 and c64, 27q 3x3 m = 5% c128: circuit 0, 21 branches, published exact values
set -u; ROOT=$(cd "$(dirname "$0")/.." && pwd); GPU=${1:?GPU id}; export CUDA_VISIBLE_DEVICES=$GPU
PYG=${PYG:?python with cupy}; export EIGEN=${EIGEN:?Eigen 3.4 include directory}
export CUDA_PATH=${CUDA_PATH:-/usr/local/cuda} GZIP=${GZIP:?OTOC2_circuits.zip}; [ -n "${CUPY_CACHE_DIR:-}" ] && export CUPY_CACHE_DIR
export PATH=/usr/local/cuda/bin:$PATH; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
echo "# PathTube $(cat $ROOT/VERSION) perf  host $(hostname -s)  GPU $GPU $(nvidia-smi -i $GPU --query-gpu=name --format=csv,noheader)  $(date '+%F %T')  load $(cut -d' ' -f1-3 /proc/loadavg)"
gmem() { nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits; }
measure() {   # name, command...: runs the command in the background, polls GPU memory while it lives (bounded by the run itself)
  local name=$1; shift; local idle peak=0 g t0=$SECONDS; idle=$(gmem)
  /usr/bin/time -v -o $W/$name.time "$@" > $W/$name.out 2>&1 & local pid=$!
  while kill -0 $pid 2>/dev/null; do g=$(gmem); [ "$g" -gt "$peak" ] && peak=$g; sleep 2; done; wait $pid; local rc=$?
  local rss; rss=$(awk -F': ' '/Maximum resident/ {printf "%.2f", $2 / 1048576}' $W/$name.time)
  echo "PERF $name wall $((SECONDS - t0)) s  host_rss $rss GB  gpu_peak $(awk -v p=$peak -v i=$idle 'BEGIN {printf "%.1f", (p - i) / 1024}') GB  exit $rc"
}
# orbital: build the engine as the tests do
( cd $W && mkdir src && cp $ROOT/core/cpp/gpu/*.cu $ROOT/core/cpp/gpu/*.cuh $ROOT/core/cpp/gpu/*.h $ROOT/core/cpp/gpu/*.cpp src/ &&
  M=$(cat $(ls src/*.cu src/*.cuh src/*.h src/*.cpp | LC_ALL=C sort) | md5sum | cut -d' ' -f1) &&
  g++ -O3 -std=c++17 -c src/frame_host.cpp -I"$EIGEN" -o frame_host.o &&
  nvcc -O3 -std=c++17 -arch=sm_120 --extended-lambda -DPT_SRC_MD5="\"$M\"" src/pathtube_gpu.cu frame_host.o -o ptgpu -lcublas ) > $W/build_core.log 2>&1 || { tail $W/build_core.log; exit 1; }
( cd $ROOT/mp/gpu && bash build.sh ) > $W/build_mp.log 2>&1 || { tail $W/build_mp.log; exit 1; }
echo; echo "## orbital"
measure orbital_neel_m131k env HOLES=center IPSTEP=1 EXPGCAP=1 DROPTOL_AUTO=0.01 DROPTOL=1e-10 $W/ptgpu 4 4 8 1.2 60 1 131072 524288
grep -c "^HubGPU" $W/orbital_neel_m131k.out | sed 's/^/  HubGPU rows: /'
echo; echo "## plaquette"
measure plaquette_4x4_k1e5 env ROT_TAU=1e-3 PART="0,1,4,5;2,3,6,7;8,9,12,13;10,11,14,15" DIMERS=2-3,4-5,6-7,8-9,10-11,14-15 VBS_UP=0 VBS_DN=12 DUMP_PREFIX=$W/pq $ROOT/mp/gpu/mpgpu 4 4 8 100000 2 0.2 0.02
grep "^step" $W/plaquette_4x4_k1e5.out | awk '{for (i = 1; i <= NF; i++) if ($i == "wall") w[NR] = $(i + 1)} END {n = NR; printf "  steps %d, wall per step (steps 2..%d): %.1f s\n", n, n, (w[n] - w[1]) / (n - 1)}'
grep "^step" $W/plaquette_4x4_k1e5.out | tail -1 | sed 's/^/  last: /'
echo; echo "## circuit"
cd $ROOT/rc/units
for spec in "23 2516582 c128" "23 2516582 c64" "27 6710886 c128"; do set -- $spec
  measure circuit_${1}q_3x3_m$2_$3 env -u PYTHONPATH NCIRC=1 PUB_EXACT=1 UNITS=3x3 PT_M=$2 DTYPE=$3 GPUS=0 $PYG rho_unit_gpu.py $1
  grep "circuit 0 on GPU" $W/circuit_${1}q_3x3_m$2_$3.out | sed 's/^/ /'
done
echo "# perf done"
