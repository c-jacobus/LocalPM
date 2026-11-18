#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q debug -N 1 --gpus-per-node 4 -t 00:30:00 -J pyr2x-hr
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/pyr2x-hr-%j.out
# 2026-11-04 (user: "try this on the 2x force mesh"; timing jobs as < 30 min debug jobs): ONE arm per job on Quijote HR sim 0,
# 1024^3, 2x mesh / 24 steps / a = 0.05, then its CPU compare vs the Gadget-III z = 0 field.
#   sbatch --export=ALL,ARM=label,ARMENV="QH_LRSRC=convf QH_PYR=1.2" slurm/pyr2x_hr_debug.sbatch
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched
S="QH_MF=2 QH_NP=24 QH_AINI=0.05"
echo "=== run $ARM ($ARMENV) $(date +%T)"
env $ARMENV $S QH_TIMEREP=1 python quijote_hr_matched_forward.py run 0 > $O/run_0_${ARM}.log 2>&1 || { echo "run FAILED"; grep -v WARN $O/run_0_${ARM}.log | tail -5; exit 1; }
grep -E "^\[run\] (PYRAMID|CONVF|TIMEREP|group 1/|dynamics total|GPU 0 peak)" $O/run_0_${ARM}.log
echo "=== compare $(date +%T)"
env $ARMENV $S JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare 0 > $O/compare_0_${ARM}.log 2>&1
grep -E "^  k " $O/compare_0_${ARM}.log
echo "=== done $(date +%T)"
