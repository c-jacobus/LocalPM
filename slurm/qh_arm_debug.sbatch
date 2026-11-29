#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/qh-arm-%x-%j.out
# 2026-11-19: ONE matched-IC Quijote arm (quijote_hr_matched_forward.py run + compare, fid512, production harness settings) as a
# short debug job; ARM_ENV = the arm's extra settings (space-separated VAR=value). Step-count study of the pair correction
# (P3M_HALO_CORRECTION_DESIGN.md sec 12.4).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
QB="QH_RES=512 QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched QH_NDEV=1 QH_LPORD=2 QH_LRSRC=convf QH_AINI=0.1 QH_C=256 QH_G=16 QH_PHYS=diffpm JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_ALLOCATOR=platform"
# final positions for the FoF catalogues (pp_hmf.py fof512): pos_<job name>.npy
ARM_ENV="$ARM_ENV QH_SAVE_POS=/pscratch/sd/c/cjacobus/hyppm_runs/pp_fast/pos_${ARM_NAME:-${SLURM_JOB_NAME}}.npy"
echo "=== $(date) arm: $ARM_ENV"
env $QB $ARM_ENV python quijote_hr_matched_forward.py run fid512 16 2>&1 | grep -v "^W0\|^I0"
env $QB $ARM_ENV JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare fid512 16 2>&1 | grep -v "^W0\|^I0"
echo "=== exit $? $(date)"
