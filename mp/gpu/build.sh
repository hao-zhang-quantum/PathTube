#!/bin/bash
# Builds the CUDA plaquette engine as mp/gpu/mpgpu. usage: EIGEN=/path/to/eigen3 [ARCH=sm_80] bash mp/gpu/build.sh
# EIGEN holds Eigen/Dense (3.4). ARCH: sm_120 (default; RTX PRO 6000 Blackwell, needs CUDA 13), sm_80 for A100. nvcc is looked up in
# /usr/local/cuda/bin first, then on PATH. The md5 of the sources is printed; record it with every run.
set -e; cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
EIGEN=${EIGEN:?set EIGEN to the Eigen 3.4 include directory}; ARCH=${ARCH:-sm_120}
echo "src md5 $(cat mp_host.hpp mp_gpu.cuh mp_engine.cuh mp_main.cu | md5sum | cut -d' ' -f1)"
nvcc -O3 -std=c++17 -arch=$ARCH --extended-lambda -I"$EIGEN" mp_main.cu -o mpgpu -lcublas
echo "built mpgpu"
