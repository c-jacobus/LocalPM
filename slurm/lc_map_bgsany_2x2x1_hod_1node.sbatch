#!/bin/bash
#SBATCH --job-name=hyppm-lc-bgsany-hod
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-bgsany-hod-%j.out
# One 4-hour chunk of the lightcone MAP on REAL DESI DR1 BGS_ANY (ATLAS's R <= 1 Gpc/h sample) on the 2 x 2 x 1 Gpc/h
# volume -- the RERUN with the PRODUCTION HALO MODEL (DESI_BGSANY_2x2x1_MAP.md sec 7). Same data, geometry (4 x 4 x 2 chunks
# of C = 256 + 24, lite device mode), chunk-local LPT-BC long range and runbook method as slurm/lc_map_bgsany_2x2x1_1node.sbatch;
# the tracer is the 10-level hod ladder (central / satellite x 10 levels + O_1, 21 channels) with theta HELD at the
# MONOTONE Abacus-BGS calibration (results/tracer_calib_abacus_bgs_z0p5_monotone.json: a2 <= 0, T4 density table at the
# most massive objects PASS -- SNAPSHOT_HALO_MAP.md; 7.17's recipe LA_TRACER_PARAM=hod + LA_TRACER_THETA_HOLD, converted to
# this geometry's coefficients at the start state). The HEFT run's linear weight went negative and the MAP dug IC troughs
# under the near-zone clusters (sec 6 of the doc); the probit gates of the ladder are bounded in [0, 1].
# Dynamics: the current defaults (CIC, 2LPT at a = 0.1, 12 steps; stamped per run dir). The calibration was made on the
# old dynamics; the occupation gates are Lagrangian (functions of delta_L alone), so the shape carries over -- recorded
# as a caveat, not verified. REAL=0 = the mock twin (same n_eff map), the decider for the near-zone IC pathology.
# Chain:  PREV=; for i in 1 2 3; do PREV=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} slurm/lc_map_bgsany_2x2x1_hod_1node.sbatch); done
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NCH=${LH_NCH:-4} LH_NZ=${LH_NZ:-2} LH_RECOMPUTE=1 LA_RAMP=0.6 LA_MHIST=4 LA_ITERS=${LA_ITERS:-50}
export LH_IC=fftfree LH_LR=${LH_LR:-lptbc} LH_DEVCACHE=${LH_DEVCACHE:-lite}      # 32 chunks: full device mode OOMs even at 80 GB
unset LH_TRACER                                                                # the ladder (code default), not HEFT
export LH_TRACER_BASIS=10 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1 LH_FSAT0=0.30 LH_TRACER_C0_MAT=0.1
export LA_TRACER_SAMPLE=1 LA_TRACER_PARAM=hod LA_TRACER_FIXED=1
export LA_TRACER_THETA_HOLD=${LA_TRACER_THETA_HOLD:--1.026632,0.0,-1.851761,-1.689788,1.625805}   # monotone BGS theta (a2 = 0)
D=/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1
if [ "${REAL:-1}" = "1" ]; then
  export LH_NBAR_MAP=${D}_nbar.npy LH_DATA=${D}_data.npy; TAG=${TAG:-lcmap_bgsany_2x2x1_hod}
else
  export LH_NBAR_MAP=${D}_nbar.npy; unset LH_DATA; TAG=${TAG:-lcmap_bgsany_mock_2x2x1_hod}   # the mock twin: the SAME footprint and n_eff(x), no data (fixed 2026-10-16: it dropped the map too)
fi
C=${C:-256}; B=${B:-auto:24}   # 2026-11-14: auto = 16 for a new run, the stamped / old value (24) for an existing one (lightcone_map_sharded.resolve_buffer)
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) chunk of $TAG (REAL=${REAL:-1}; NCH $LH_NCH NZ $LH_NZ C $C B $B; LR $LH_LR; hod theta held $LA_TRACER_THETA_HOLD; devcache $LH_DEVCACHE) on $(hostname) ==="
${LAUNCH-srun -n 1 -G 4} python lightcone_map_sharded.py $C $B $TAG
echo "=== $(date) exit $? ==="
