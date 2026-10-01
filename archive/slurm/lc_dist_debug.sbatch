#!/bin/bash
#SBATCH --job-name=hyppm-lc-distdbg
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-distdbg-%j.out
#
# Validation of the multi-node path: the C = 64, 4 x 4 x 1 chunk lightcone model's forward and gradient on 2
# nodes (LH_DIST=1, 2 groups per node) must equal the single-node result (galaxy field std and the
# directional adjoint printed by `check`: single node, FFT-free ICs: std 6.2243, adjoint -5.833970e+04).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_DIST=1 LH_NCH=4 LH_IC=fftfree LH_CHECK_H=3e-2 LH_RECOMPUTE=${LH_RECOMPUTE:-1}
cd /global/u1/c/cjacobus/LocalPM/investigations
srun -N 2 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_hmc_mosaic.py check 64 32
echo "=== $(date) exit $? ==="
