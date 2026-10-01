#!/bin/bash
#SBATCH --job-name=hyppm-lc-hmcdesi
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmcdesi-%j.out
# One 4-HOUR CHUNK of the HMC over the DESI DR1-like 2 x 2 x 0.25 Gpc/h equatorial slab (LA_MODE=hmc): Wiener-CR
# start, Gaussian multiscale warm-up, taper-matched probe mass, L = 20, dual-averaged eps. Resumes from
# hmc/hmc_state.json + x_r0.npy (setup and level Fishers cached in the tag's directory) and stops before the wall
# clock. 80 GB GPUs: the interactive run that started it used the full device-resident mode (~26 min/trajectory).
# Chain:  for i in 1 2 3; do PREV=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} THIS); done
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=16 LH_NCH=8 LH_NZ=1 LH_RECOMPUTE=1 LA_ITERS=100 LA_STRIDE=1
export LH_NBAR_MAP=/pscratch/sd/c/cjacobus/desi_dr1_nbar_slab2x2x025.npy
export LA_MODE=hmc LA_HMC_N=${LA_HMC_N:-300} LA_HMC_L=${LA_HMC_L:-20} LA_HMC_ADAPT=${LA_HMC_ADAPT:-40} LA_AUTORESUME=0
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lchmc_desi_slab}
echo "=== $(date) HMC chunk of $TAG on $(hostname) ==="
srun -n 1 -G 4 python lightcone_map_sharded.py 128 32 $TAG
echo "=== $(date) exit $? ==="
