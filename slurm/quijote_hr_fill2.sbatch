#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 -t 2:30:00 --gpus-per-node=4 -J qh-fill2
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/qh-fill2-%j.out
# The start-epoch x step-count ridge at 1024^3 / 2x mesh / chunk-local evolved source (2026-10-23): 2x/48 from a = 0.025, 2x/36 from a = 0.05.
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
R=/global/u1/c/cjacobus/LocalPM/results
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched
run_missing() {
  local S=$1 T=$2; shift 2
  if [ -f $R/quijote_hr_matched_${S}_${T}.json ]; then echo "=== have $S $T"; return; fi
  echo "=== run $S $T $(date +%T)"
  env "$@" python quijote_hr_matched_forward.py run $S > $O/run_${S}_${T}_fill.log 2>&1 || { echo "    run failed"; tail -5 $O/run_${S}_${T}_fill.log; return; }
  env "$@" JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare $S > $O/compare_${S}_${T}_fill.log 2>&1
  grep -E "^\[compare|^  k " $O/compare_${S}_${T}_fill.log
}
run_missing 0 b24_g8_mf2_np48_a0.025_local QH_LRSRC=local QH_MF=2 QH_NP=48 QH_AINI=0.025
run_missing 0 b24_g8_mf2_np36_a0.05_local QH_LRSRC=local QH_MF=2 QH_NP=36 QH_AINI=0.05
QH_FIG=_spec QH_TAGS="b24_g8_mf2_np24_local,b24_g8_mf2_np24_a0.05_local,b24_g8_mf2_np24_a0.025_local,b24_g8_mf2_np48_local,b24_g8_mf2_np48_a0.05_local,b24_g8_mf2_np48_a0.025_local,b24_g8_mf2_np36_a0.05_local" \
  JAX_PLATFORMS=cpu python quijote_hr_matched_plot.py 0 2>&1 | grep -v "findfont\|WARNING" | tail -10
echo "=== $(date) done"
