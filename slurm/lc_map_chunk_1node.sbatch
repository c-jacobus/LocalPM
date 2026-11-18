#!/bin/bash
#SBATCH --job-name=hyppm-lc-map1c
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-map1c-%j.out
# One 4-HOUR CHUNK of the sharded lightcone MAP (sec 60's loop) on one node. The driver resumes by itself from the
# tag's saved state (state every iteration, setup / Fisher / refreshed mass / movie frames cached) and stops
# cleanly before the wall clock, so a run is a CHAIN of these:  slurm/lc_chain.sh 1 TAG N_CHUNKS [after JOBID]
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NCH=${LH_NCH:-6} LH_NZ=${LH_NZ:-1} LH_RECOMPUTE=1
export LA_RAMP=0.6 LA_MHIST=${LA_MHIST:-4} LA_ITERS=${LA_ITERS:-100}
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lcmap_nch${LH_NCH}_sharded}
echo "=== $(date) chunk of $TAG (NCH $LH_NCH NZ $LH_NZ, $LA_ITERS its) on $(hostname) ==="
srun -n 1 -G 4 python lightcone_map_sharded.py 256 auto:32 $TAG
echo "=== $(date) exit $? ==="
