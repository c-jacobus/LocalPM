#!/bin/bash
#SBATCH --job-name=hyppm-lc-bgstr
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-bgstr-%j.out
# REALISTIC_HALO_MODEL.md S2: one 4-hour chunk of the lightcone MAP on the DESI BGS 2 x 2 x 0.25 Gpc/h slab geometry
# (DESI_BGS_REAL_DATA_TEST.md), with the tracer nuisance channels profiled (LH_TRACER_BASIS mass hats + O_1 matter).
# REAL=1 fits the DESI DR1 BGS data; REAL=0 fits the model's own mock in the same footprint and noise (the decider:
# the nuisances must come back at c0 and the IC amplitude in the footprint at ~1). Resumes from the tag; chain with
#   for i in 1 2; do PREV=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} --export=ALL,TAG=..,REAL=.. $0); done
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NCH=8 LH_NZ=1 LH_RECOMPUTE=1 LA_RAMP=0.6 LA_MHIST=4 LA_ITERS=${LA_ITERS:-100}
export LH_TRACER_BASIS=${LH_TRACER_BASIS:-3} LH_TRACER_MATTER=${LH_TRACER_MATTER:-1} LA_TRACER_PRIOR=${LA_TRACER_PRIOR:-0.5}
export LH_NBAR_MAP=/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_nbar.npy
if [ "${REAL:-1}" = "1" ]; then
  export LH_DATA=/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_data.npy
  TAG=${TAG:-lcmap_desi_bgs_tracer}
else
  unset LH_DATA
  TAG=${TAG:-lcmap_bgs_mock_tracer}
fi
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) chunk of $TAG (REAL=${REAL:-1}; basis $LH_TRACER_BASIS matter $LH_TRACER_MATTER prior $LA_TRACER_PRIOR) on $(hostname) ==="
srun -n 1 -G 4 python lightcone_map_sharded.py 128 auto:32 $TAG
echo "=== $(date) exit $? ==="
