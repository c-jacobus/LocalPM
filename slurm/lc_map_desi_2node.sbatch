#!/bin/bash
#SBATCH --job-name=hyppm-lc-desi2n
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-desi2n-%j.out
# One 4-hour chunk of the DESI DR1-like 2 x 2 x 0.25 Gpc/h equatorial-slab lightcone MAP on TWO nodes (8 GPUs):
# 8 x 8 x 1 chunks of 250 Mpc/h (C = 128), each rank owning an x-slab of 4 chunk columns; footprint n_bar(x) from
# make_desi_nbar.py (BGS_BRIGHT-21.5 + LRG); sec 60/61 loop + draw-centred prior + pCN centre steps + mode-wise
# Fisher kicks. Auto-resumes from the tag's state; chain with --dependency=afterany for more chunks.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_DIST=1 LH_NCH=8 LH_NZ=1 LH_RECOMPUTE=1 LH_NCAL=${LH_NCAL:-3}
export LA_RAMP=0.6 LA_MHIST=4 LA_ITERS=${LA_ITERS:-100}
export LH_NBAR_MAP=/pscratch/sd/c/cjacobus/desi_dr1_nbar_slab2x2x025.npy
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lcmap_desi_slab_2n}
echo "=== $(date) chunk of $TAG on 2 nodes ==="
srun -N 2 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 128 auto:32 $TAG
echo "=== $(date) exit $? ==="
