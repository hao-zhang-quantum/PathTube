#!/bin/bash
# Hubbard quench with orbital units: 4x4, U = 8, one hole at the centre, Neel state to t = 1.2, 131072 determinants kept.
# Builds the engine into build/ and writes every step to ms.res (staggered magnetization, doublon density).
# usage: EIGEN=/path/to/eigen3 bash examples/hubbard_orbital.sh       (ARCH=sm_80 for A100)
# All arguments and switches: header of core/cpp/gpu/pathtube_gpu.cu. If nvcc refuses your g++ as too new: export NVCC_CCBIN=g++-13.
set -eu; cd "$(dirname "$0")/.."; : "${EIGEN:?set EIGEN to the Eigen 3.4 directory that holds Eigen/ and unsupported/}"; ARCH=${ARCH:-sm_120}; G=core/cpp/gpu; mkdir -p build
g++  -O3 -std=c++17 -c $G/frame_host.cpp -I"$EIGEN" -o build/frame_host.o
nvcc -O3 -std=c++17 -arch=$ARCH --extended-lambda $G/pathtube_gpu.cu build/frame_host.o -o build/ptgpu -lcublas
HOLES=center IPSTEP=1 EXPGCAP=1 DROPTOL_AUTO=0.01 DROPTOL=1e-10 VERB=1 RESULTS=ms.res build/ptgpu 4 4 8 1.2 120 1 131072 524288
