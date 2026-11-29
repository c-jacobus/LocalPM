#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:20:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-mproc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-multiproc-primitives-%j.out
# 2026-11-18: the multi-process primitives of the host-overhead work (device halo exchange, DistFFT on the device, the job-wide coarse split)
# in the two production layouts: 2 processes x 4 GPUs (slab driver, one process per node) and 8 processes x 1 GPU (block frame).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_DIST=1 HYPPM_PHYSICS=diffpm
cd /global/u1/c/cjacobus/LocalPM
F="\[mp|\[coarse_dist|Error|error|Traceback|Segmentation|assert|Killed|RESOURCE"
echo "=== $(date +%T) 2 x 4 GPUs"
LH_LOCAL_GPUS=4 srun -N 2 -n 2 --ntasks-per-node=1 -c 128 --gpus-per-node=4 python tests/diffpm/multiproc_primitives_check.py 2>&1 | grep -E "$F" | cut -c1-200
LH_LOCAL_GPUS=4 srun -N 2 -n 2 --ntasks-per-node=1 -c 128 --gpus-per-node=4 python tests/diffpm/coarse_dist_check.py 2>&1 | grep -E "$F" | cut -c1-200
echo "=== $(date +%T) 8 x 1 GPU"
LH_GPU_PER_PROC=1 srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-node=4 python tests/diffpm/multiproc_primitives_check.py 2>&1 | grep -E "$F" | cut -c1-200
LH_GPU_PER_PROC=1 srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-node=4 python tests/diffpm/coarse_dist_check.py 2>&1 | grep -E "$F" | cut -c1-200
echo "=== $(date +%T) done"
