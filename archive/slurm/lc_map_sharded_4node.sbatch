#!/bin/bash
#SBATCH --job-name=hyppm-lc-shmap4
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 48:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-shmap4-%j.out
#
# Slab-sharded lightcone MAP anneal (investigations/lightcone_map_sharded.py) on a 4 x 4 x 1 Gpc/h plane:
# 8 x 8 x 2 chunks of 500 Mpc/h (C = 256, dx = 1.953), 2048^2 x 512 cells, FFT-free chunked ICs, observer at the
# centre, R_obs = 2 Gpc/h. 4 nodes (LH_DIST=1): each owns an x-slab of 2 chunk columns (32 chunks = 8 GPU
# groups) + a 105-cell halo; only the L0 coarse grids are global. Recipe: the validated anneal.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=16 LH_DIST=1 LH_NCH=8 LH_NZ=2 LH_RECOMPUTE=1 LH_NCAL=${LH_NCAL:-2}
export LA_STOPS=12 LA_RAMP=0.6 LA_MHIST=${LA_MHIST:-4} LA_ITERS=${LA_ITERS:-90}
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lcmap_4x4x1_sharded}
echo "=== $(date) sharded MAP 4x4x1 Gpc/h on 4 nodes ($TAG) ==="
srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 256 32 $TAG
echo "=== $(date) exit $? ==="
