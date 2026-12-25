#!/bin/bash
# Example batch script for a Slurm cluster (edit the lines marked EDIT). Four nodes with four 80 GB A100 each: the published W35 run
# (1200 values) takes about 37 node-hours, so about 9-10 hours here; resubmitting the same script continues where it stopped.
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -J pathtube65
#SBATCH --exclusive
#SBATCH --mem=0
## EDIT: account, partition or constraint for 80 GB A100 nodes, e.g.  #SBATCH -A <account>  and  #SBATCH -C <constraint>
set -u
cd "${SLURM_SUBMIT_DIR:?submit from repro/65q_worldlines}"          # sbatch runs a copy of this script; work from the submit directory
export PY=${PY:-python3}                       # EDIT: a python with numpy and cupy
export GCACHE=${GCACHE:?run fetch_data.sh first}
export OUT=${OUT:-$PWD/out_w35} WORKROOT=${WORKROOT:?a fast scratch directory}
CPN=${SLURM_JOB_CPUS_PER_NODE%%(*}; CPN=${CPN%%,*}        # cores per node (set by sbatch and salloc, e.g. "128(x4)")
srun --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=$CPN --cpu-bind=none bash run_node.sh   # all cores to the 4 ranks
