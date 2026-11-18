#!/bin/bash
#SBATCH --job-name=hyppm-hmc-bgshod
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmc-bgshod-%j.out
# REALISTIC_HALO_MODEL.md 7.18: one 4-hour chunk of the joint (phases, tracer) HMC on DESI DR1 BGS with the new tracer,
# following the recipe of 7.15-7.17:
#   start from the held-theta MAP endpoint (lcmap_desi_bgs_hod, iteration 31, frozen copy below);
#   band-limited likelihood k <= 0.4 (the band the MAP phases describe) with a short multiscale warm-up on top;
#   10-level hod tracer, theta started and prior-centred at the Abacus BGS calibration; occupation slope / curvature
#   free (sd 1), satellite intercept / slope and O_1 held by a tight calibrated prior (sd 0.05); block 2 phase-only : 1 joint;
#   the stochastic-noise term (7.16), its s(k) measured at the DESI MAP endpoint by the FIRST chunk (LA_DIAG=stoch).
# Resumes from hmc/hmc_state.json; chain with --dependency=afterany.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NCH=8 LH_NZ=1 LH_RECOMPUTE=1
export LH_NBAR_MAP=/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_nbar.npy LH_DATA=/pscratch/sd/c/cjacobus/desi_bgs_slab2x2x025_data.npy
export LH_TRACER_BASIS=10 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1 LH_FSAT0=0.30 LH_TRACER_C0_MAT=0.1
RUNS=/pscratch/sd/c/cjacobus/hyppm_runs
MAPEND=$RUNS/desi_bgs_hod_map_endpoint_it31.npy
CHOLD=$(cat $RUNS/desi_bgs_hod_chold.txt)
THETA=-0.109848,0.913169,-1.681736,0.268978,1.263856          # results/tracer_calib_abacus_bgs.json
STOCH=/global/u1/c/cjacobus/LocalPM/results/tracer_stoch_desi_bgs_hod_mapend.json
TAG=${TAG:-lchmc_desi_bgs_hod}
cd /global/u1/c/cjacobus/LocalPM/investigations
if [ ! -f $STOCH ]; then
  echo "=== $(date) measuring s(k) at the DESI MAP endpoint ==="
  LA_TRACER_C_HOLD=$CHOLD LA_DIAG=stoch LA_DIAG_X=$MAPEND LA_STOCH_N=4 LA_SMOKE=1 LA_AUTORESUME=0 \
    srun -n 1 -G 4 python lightcone_map_sharded.py 128 auto:32 desi_bgs_hod_mapend
  [ -f /global/u1/c/cjacobus/LocalPM/results/tracer_stoch_desi_bgs_hod_mapend.json ] || { echo "stoch measurement failed"; exit 1; }
fi
export LA_MODE=hmc LA_TRACER_SAMPLE=1 LA_TRACER_PARAM=hod LA_TRACER_C_HOLD=$CHOLD
export LA_TP_HOD_MU=$THETA LA_TRACER_THETA0=$THETA LA_TP_HOD_SD=1,1,0.05,0.05,0.05
export LA_TRACER_WARM=hold LA_TRACER_SAMPLE_FROM=0 LA_TRACER_BLOCK=2
export LA_HMC_START=$MAPEND LA_HMC_KMAX=0.4 LA_STOCH_NOISE=$STOCH
export LA_HMC_L=${LA_HMC_L:-6} LA_HMC_N=${LA_HMC_N:-400} LA_HMC_ADAPT=${LA_HMC_ADAPT:-25} LA_HMC_EPS0=0.03 LA_MSL_NSCALE=${LA_MSL_NSCALE:-0.01}
echo "=== $(date) HMC chunk of $TAG on $(hostname) ==="
srun -n 1 -G 4 python lightcone_map_sharded.py 128 auto:32 $TAG
echo "=== $(date) exit $? ==="
