#!/bin/bash
#SBATCH --job-name=hyppm-lc-map4c
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-map4c-%j.out
# One 4-HOUR CHUNK of the slab-sharded 4 x 4 x 1 Gpc/h lightcone MAP on 4 nodes (see lc_map_chunk_1node.sbatch).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_DIST=1 LH_NCH=${LH_NCH:-8} LH_NZ=${LH_NZ:-2} LH_RECOMPUTE=1 LH_NCAL=${LH_NCAL:-2}
export LA_RAMP=0.6 LA_MHIST=${LA_MHIST:-4} LA_ITERS=${LA_ITERS:-100}
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lcmap_4x4x1_sharded}
echo "=== $(date) chunk of $TAG (NCH $LH_NCH NZ $LH_NZ, $LA_ITERS its) on 4 nodes ==="
srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 256 auto:32 $TAG
echo "=== $(date) exit $? ==="
