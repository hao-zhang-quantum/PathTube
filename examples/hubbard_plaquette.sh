#!/bin/bash
# Hubbard quench with plaquette units: 4x4, U = 8, from singlet pairs to t = 1.2, 10000 configurations kept.
# Builds the engine, writes snapshots mp_s*.bin and reads the staggered magnetization and the doublon density from them into ms_plaquette.tsv.
# usage: EIGEN=/path/to/eigen3 bash examples/hubbard_plaquette.sh     (ARCH=sm_80 for A100)
# All arguments and switches: header of mp/gpu/mp_main.cu. If nvcc refuses your g++ as too new: export NVCC_CCBIN=g++-13.
set -eu; cd "$(dirname "$0")/.."; : "${EIGEN:?set EIGEN to the Eigen 3.4 directory that holds Eigen/ and unsupported/}"; export EIGEN; bash mp/gpu/build.sh
export PART="0,1,4,5;2,3,6,7;8,9,12,13;10,11,14,15"
DIMERS=2-3,4-5,6-7,8-9,10-11,14-15 VBS_UP=0 VBS_DN=12 ROT_TAU=1e-3 \
  mp/gpu/mpgpu 4 4 8 10000 2 1.2 0.02
${PY:-python3} mp/tools/measure_ms.py 4 4 mp 0.02 ms_plaquette.tsv      # needs numpy
