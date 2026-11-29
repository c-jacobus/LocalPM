#!/bin/bash
#SBATCH --job-name=hyppm-thetabox
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/hydro-thetabox-%j.out
# HMC posterior of the 9 hydro sub-grid parameters at FIXED phases (investigations/hydro_theta_hmc.py; FLUID_RESULTS sec 20), one code per
# GPU (TNG / SIMBA / Astrid), likelihood LIK = summary | field. 256^3 x 96 steps. Each run resumes by itself: chain the job (afterany).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
LIK=${LIK:-summary}
export HT_BOX=1   # FLUID_RESULTS 20.14: per-code CAMELS-like box prior + its corner schedule (user choice)
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) theta HMC, likelihood $LIK, on $(hostname) ==="
i=0
for S in TNG SIMBA Astrid; do
  CUDA_VISIBLE_DEVICES=$i python -u hydro_theta_hmc.py $S $LIK ${S}_${LIK}_box > /global/u1/c/cjacobus/LocalPM/results/hydro-thetabox-$S-$LIK-${SLURM_JOB_ID}.log 2>&1 &
  i=$((i + 1))
done
wait
echo "=== $(date) chunk done ==="
