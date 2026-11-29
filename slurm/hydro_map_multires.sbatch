#!/bin/bash
#SBATCH --job-name=hyppm-hmapmr
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/hydro-mapmr-%j.out
# MULTI-RESOLUTION hydro field-level MAP (investigations/hydro_map.py; FLUID_RESULTS sec 19), the nested-tier rule of
# hyppm/lightcone/nested.py applied to the hydro forward: STAGE=1 solves the phases on 128^3 (gradients ~5x cheaper), STAGE=2 embeds
# each 128^3 solution into 256^3 (restrict(x_256) = x_128; new modes from the prior draw) and continues there with its own Fisher, the
# band ramp starting at k_cap / 2. One target per GPU: control_TNG / TNG / SIMBA / Astrid. Each run resumes by itself (chain chunks).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
STAGE=${STAGE:-1}
R=/pscratch/sd/c/cjacobus/hyppm_runs/hydro_map
export HM_STEPS=${HM_STEPS:-96} HM_KCAP=${HM_KCAP:-1.5}
if [ "$STAGE" = 1 ]; then
  export HM_N=128 HM_ITERS=${HM_ITERS:-150} HM_STOPS=${HM_STOPS:-25}
else
  export HM_N=256 HM_ITERS=${HM_ITERS:-80} HM_STOPS=${HM_STOPS:-8} HM_KSTART=0.5
fi
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) multires stage $STAGE (n $HM_N, iters $HM_ITERS) on $(hostname) ==="
i=0
for T in control_TNG TNG SIMBA Astrid; do
  if [ "$STAGE" = 1 ]; then
    CUDA_VISIBLE_DEVICES=$i python -u hydro_map.py $T hmr128_$T > /global/u1/c/cjacobus/LocalPM/results/hydro-mapmr-s1-$T-${SLURM_JOB_ID}.log 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$i HM_INIT_FROM=$R/hmr128_$T python -u hydro_map.py $T hmr256_$T > /global/u1/c/cjacobus/LocalPM/results/hydro-mapmr-s2-$T-${SLURM_JOB_ID}.log 2>&1 &
  fi
  i=$((i + 1))
done
wait
echo "=== $(date) stage $STAGE chunk done ==="
