#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:10:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-wvparams
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-wavelet-params-%j.out
# 2026-11-20: DIFFPM_DESIGN.md section 14 step 2 -- the wavelet parameter layer on sharded frames (hyppm/ic/wavelet_params.py), 8 one-GPU
# MPI ranks on 2 nodes, float64: each rank's owned noise block from its coefficient blocks vs the periodic global synthesis; adjoint identity.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 LH_DIST=1 LH_TRANSPORT=mpi
cd /global/u1/c/cjacobus/LocalPM
srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1 python tests/diffpm/wavelet_params_check.py 2>&1 | grep -E "\[wvp r(0|5)|FAIL|Error|Traceback|assert" | cut -c1-240
echo "=== $(date +%T) done"
