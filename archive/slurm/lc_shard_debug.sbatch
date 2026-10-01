#!/bin/bash
#SBATCH --job-name=hyppm-lc-shdbg
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-shdbg-%j.out
# 2-node gates of the slab-sharded path (C = 64, 4 x 4 x 1 chunks): (1) each rank's slab of the sharded model
# == the global model; (2) the sharded driver's full-objective gradient vs central finite differences.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_DIST=1 LH_NCH=4 LH_IC=fftfree LH_RECOMPUTE=1 LH_NCAL=2
cd /global/u1/c/cjacobus/LocalPM/investigations
# gate 1 passed (59044986): srun ... python test_shard_model.py 64 32
LA_CHECK=1 srun -N 2 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 64 32 shdbg_check
echo "=== $(date) exit $? ==="
