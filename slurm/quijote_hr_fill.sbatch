#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 -t 4:00:00 --gpus-per-node=4 -J qh-fill
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/qh-fill-%j.out
# Fills in the Quijote HR matched-IC variants whose records are missing (the 2026-10-23 spec search / no-split tests), then the figure.
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
R=/global/u1/c/cjacobus/LocalPM/results
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched
run_missing() {  # $1 sim, $2 tag, rest env
  local S=$1 T=$2; shift 2
  if [ -f $R/quijote_hr_matched_${S}_${T}.json ]; then echo "=== have $S $T"; return; fi
  echo "=== run $S $T $(date +%T)"
  env "$@" python quijote_hr_matched_forward.py run $S > $O/run_${S}_${T}_fill.log 2>&1 || { echo "    run failed"; tail -5 $O/run_${S}_${T}_fill.log; return; }
  env "$@" JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare $S > $O/compare_${S}_${T}_fill.log 2>&1
  grep -E "^\[compare|^  k " $O/compare_${S}_${T}_fill.log
}
run_missing 0 b24_g8_nosplit QH_LRSRC=nosplit
run_missing 0 b24_g8_mf2_np48_local QH_LRSRC=local QH_MF=2 QH_NP=48
run_missing 0 b24_g8_mf3_np24_local QH_LRSRC=local QH_MF=3 QH_NP=24
run_missing 0 b24_g8_mf2_np24_nosplit QH_LRSRC=nosplit QH_MF=2 QH_NP=24
run_missing 0 b24_g8_mf2_np24_a0.05_local QH_LRSRC=local QH_MF=2 QH_NP=24 QH_AINI=0.05
run_missing 0 b24_g8_np24_local QH_LRSRC=local QH_NP=24
run_missing 0 b24_g8_nosplit_nv8 QH_LRSRC=nosplit QH_NS_NV=8 QH_NS_NDC=8
run_missing 0 b24_g8_mf2_np24_a0.025_local QH_LRSRC=local QH_MF=2 QH_NP=24 QH_AINI=0.025
run_missing 0 b24_g8_mf2_np48_a0.05_local QH_LRSRC=local QH_MF=2 QH_NP=48 QH_AINI=0.05
run_missing 1 b24_g8_mf2_np24_a0.05_local QH_LRSRC=local QH_MF=2 QH_NP=24 QH_AINI=0.05
run_missing 0 b24_g8_mf3_np24_a0.05_local QH_LRSRC=local QH_MF=3 QH_NP=24 QH_AINI=0.05
run_missing 1 b24_g8_mf2_np24_local QH_LRSRC=local QH_MF=2 QH_NP=24
QH_TAGS="b24_g8,b24_g8_local,b24_g8_mf2_np24_local,b24_g8_mf2_np48_local,b24_g8_mf2_np24_a0.05_local,b24_g8_mf2_np24_a0.025_local,b24_g8_mf2_np48_a0.05_local,b24_g8_mf3_np24_a0.05_local" \
  JAX_PLATFORMS=cpu python quijote_hr_matched_plot.py 0 1 2>&1 | grep -v "findfont\|WARNING" | tail -12
echo "=== $(date) done"
