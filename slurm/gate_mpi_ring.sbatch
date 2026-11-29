#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:10:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-mpiring
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-mpi-ring-%j.out
# 2026-11-20: step 0 of the tree-runtime plan (DIFFPM_DESIGN.md section 14): host-staged MPI between one-GPU processes, in the
# hyperion environment (mpi4py on cray-mpich; no jax.distributed). 8 ranks on 2 nodes, 64 MB and 512 MB buffers.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM
S="srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1"
echo "=== $(date +%T) 64 MB"
MPIR_MB=64 MPIR_TAG=n8_64mb $S python tests/diffpm/mpi_ring_check.py 2>&1 | grep -E "\[mpi-ring|Error|error|Traceback|Segmentation|assert|Killed" | cut -c1-240
echo "=== $(date +%T) 512 MB"
MPIR_MB=512 MPIR_TAG=n8_512mb $S python tests/diffpm/mpi_ring_check.py 2>&1 | grep -E "\[mpi-ring|Error|error|Traceback|Segmentation|assert|Killed" | cut -c1-240
echo "=== $(date +%T) done"
