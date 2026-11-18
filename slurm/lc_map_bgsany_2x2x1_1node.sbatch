#!/bin/bash
#SBATCH --job-name=hyppm-lc-bgsany
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-bgsany-%j.out
# One 4-hour chunk of the lightcone MAP on REAL DESI DR1 BGS_ANY -- ATLAS's R <= 1 Gpc/h sample
# (cg_wiener/configs/desi_dr1_bgsany_r1000_rsd.yaml: BGS_ANY NGC + SGC, z < 0.3661) -- on a 2 x 2 x 1 Gpc/h equatorial
# volume with the observer at its centre (DESI_BGSANY_2x2x1_MAP.md). Layout: 4 x 4 x 2 chunks of C = 256 (+24), the
# 40 GB-node layout (2 x 2 x 1 chunks of C = 512 need 80 GB GPUs: 65 GB per chunk). Method = LIGHTCONE_MAP_RUNBOOK.md
# sec 1 (all defaults) with
#   * chunk-local long range with LPT boundary conditions, LH_LR=lptbc (GRAVITY_SPLIT_RESULTS "Chunk-local long range":
#     gated ~1e-4 vs the global solve; B = 24 is the knee set by the short-range reach);
#   * the HEFT + FoG tracer (user default since 2026-10-06), 5 channels in the mean-subtracted basis (7.24), coefficients
#     held at c0 for the first 60% of the schedule and PROFILED after it (the code default; 7.4 measured why not earlier),
#     signed, with the 7.24 priors (sd 0.5 0.5 1 1 5 about c0). c0 = (1, 0.3, 0, 0, 0) = linear bias ~1.3 (ATLAS's
#     real-space b(z) for BGS_ANY, 1.2-1.4); FoG f_s = 0.25, sigma_1 = 4 Mpc/h FIXED (not calibrated for BGS_ANY;
#     the kernel is bounded, 1 - f_s <= K <= 1).
# Data: MDB_CONFIG=.../desi_dr1_bgsany_r1000_rsd.yaml make_desi_bgs_data.py 4 2 256 /pscratch/sd/c/cjacobus/desi_bgsany_2x2x1
# REAL=0 fits the model's own mock in the same footprint (the decider for the nuisance machinery). Resumes from the tag;
# chain:  PREV=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} slurm/lc_map_bgsany_2x2x1_1node.sbatch)
# Interactive, inside an allocation:  LAUNCH= LA_END_TIME=<epoch> bash slurm/lc_map_bgsany_2x2x1_1node.sbatch
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NCH=${LH_NCH:-4} LH_NZ=${LH_NZ:-2} LH_RECOMPUTE=1 LA_RAMP=0.6 LA_MHIST=4 LA_ITERS=${LA_ITERS:-50}   # 50-iteration schedule (7.17's real-data length): ~290 s/it here, two refreshes ~28 min each
export LH_IC=fftfree LH_LR=${LH_LR:-lptbc} LH_DEVCACHE=${LH_DEVCACHE:-lite}      # 32 chunks: full device mode OOMs even at 80 GB
export LH_TRACER=heft LH_HEFT_MODE=channels LH_HEFT_C0=${LH_HEFT_C0:-1,0.3,0,0,0} LH_HEFT_FS=${LH_HEFT_FS:-0.25} LH_HEFT_SIG=${LH_HEFT_SIG:-4.0}
export LH_HEFT_ORTHO=/global/u1/c/cjacobus/LocalPM/results/heft_meansub_constants_abacus.json
export LA_TRACER_NONNEG=0 LA_TRACER_PRIOR_SD=${LA_TRACER_PRIOR_SD:-0.5,0.5,1,1,5}
# LA_TRACER_FIXED=1 (default since iteration 37 of the first run, 2026-10-16 03:00): profiling the 5 HEFT terms from 60% of the
# schedule (c_lap -> 2.7) sent the realisation's IC excess kurtosis 0.04 -> 0.27 -> 0.73 in six iterations -- the
# peak-planting signature; the coefficients are HELD at c0 (REALISTIC_HALO_MODEL 7.25: hold the bias terms at a MAP).
# LA_TRACER_FIXED=0 restores the profiled arm (for the mock twin, REAL=0).
export LA_TRACER_FIXED=${LA_TRACER_FIXED:-1}
# held coefficients: LA_TRACER_C_HOLD = c0 makes the driver take the single-FFT / combined-field objective (exact; one
# global FFT instead of one per channel, LIGHTCONE_MAP_RUNBOOK sec 2)
[ "$LA_TRACER_FIXED" = "1" ] && export LA_TRACER_C_HOLD=${LA_TRACER_C_HOLD:-$LH_HEFT_C0}
D=/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1
# BGSANY_NBAR: the noise map; ${D}_nbar_od351.npy = the same n_eff(x) floored by ATLAS's BGS_ANY over-dispersion
# P_eps = 351 (Mpc/h)^3 (n_eff' = 1/(1/n_eff + P_eps); DESI_BGSANY_2x2x1_MAP.md sec 8), default the raw map
NBAR=${BGSANY_NBAR:-${D}_nbar.npy}
# BGSANY_NBAR_GEN (2026-10-19): for a mock (REAL=0) only -- the map the mock's NOISE is drawn from (LH_NBAR_GEN), e.g. the raw
# ${D}_nbar.npy while the likelihood uses the floored map: the faithful twin (DESI_BGSANY_2x2x1_MAP.md sec 11)
[ -n "${BGSANY_NBAR_GEN:-}" ] && export LH_NBAR_GEN=$BGSANY_NBAR_GEN
if [ "${REAL:-1}" = "1" ]; then
  export LH_NBAR_MAP=$NBAR LH_DATA=${BGSANY_DATA:-${D}_data.npy}; TAG=${TAG:-lcmap_bgsany_2x2x1}   # BGSANY_DATA: e.g. ${D}_data_edge1e-2.npy with the matching _nbar_edge1e-2[_od351] map (sec 12 mask-edge cut)
else
  export LH_NBAR_MAP=$NBAR; unset LH_DATA; TAG=${TAG:-lcmap_bgsany_mock_2x2x1}   # the mock twin: the SAME footprint and n_eff(x), no data (fixed 2026-10-16: it dropped the map too)
  export LH_NOISE_CIC=${LH_NOISE_CIC:-1}   # 2026-10-19: the mock's noise CIC-deposited like the data's (per-cell variance 0.30 of nominal, Jing C2 spectrum)
fi
C=${C:-256}; B=${B:-auto:24}   # 2026-11-14: auto = 16 for a new run, the stamped / old value (24) for an existing one (lightcone_map_sharded.resolve_buffer)
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) chunk of $TAG (REAL=${REAL:-1}; NCH $LH_NCH NZ $LH_NZ C $C B $B; LR $LH_LR; HEFT c0 $LH_HEFT_C0 f_s $LH_HEFT_FS sigma $LH_HEFT_SIG fixed $LA_TRACER_FIXED; nbar $NBAR gen ${LH_NBAR_GEN:-same} cic ${LH_NOISE_CIC:-0}; sched ${LA_SCHED_ITERS:-$LA_ITERS}/$LA_ITERS; devcache $LH_DEVCACHE) on $(hostname) ==="
${LAUNCH-srun -n 1 -G 4} python lightcone_map_sharded.py $C $B $TAG
echo "=== $(date) exit $? ==="
