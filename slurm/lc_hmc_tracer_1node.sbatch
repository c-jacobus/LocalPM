#!/bin/bash
#SBATCH --job-name=hyppm-lc-hmctr
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmctr-%j.out
# REALISTIC_HALO_MODEL.md 7.10: one 4-hour chunk of the lightcone HMC with the S3 tracer coefficients SAMPLED jointly
# with the phases (LA_TRACER_SAMPLE=1: prior on per-hat amplitude / satellite fraction / O_1, dense Fisher mass on them).
# GEOM=1gpc: the 1 x 1 x 0.25 Gpc/h mock of 7.4/7.8 (truth = S3 at c0; the test: the theta posterior must cover c0 and
# the realisation must not grow the radial streaks of the profiled MAP). GEOM=bgs REAL=1: DESI DR1 BGS on the slab.
# Resumes from the tag (hmc/ state); chain with --dependency=afterany.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NZ=1 LH_RECOMPUTE=1 LA_MODE=hmc
export LH_TRACER_BASIS=3 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1 LA_TRACER_SAMPLE=1
export LA_HMC_L=${LA_HMC_L:-20} LA_HMC_N=${LA_HMC_N:-200} LA_HMC_ADAPT=${LA_HMC_ADAPT:-40}
if [ "${GEOM:-1gpc}" = "bgs" ]; then
  export LH_NCH=8 LH_NBAR_MAP=/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_nbar.npy
  [ "${REAL:-0}" = "1" ] && export LH_DATA=/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_data.npy
  TAG=${TAG:-lchmc_bgs_tracer_sampled}
else
  export LH_NCH=4
  TAG=${TAG:-lchmc_1gpc_tracer_sampled}
fi
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) HMC chunk of $TAG (GEOM=${GEOM:-1gpc} REAL=${REAL:-0}) on $(hostname) ==="
srun -n 1 -G 4 python lightcone_map_sharded.py 128 auto:32 $TAG
echo "=== $(date) exit $? ==="
