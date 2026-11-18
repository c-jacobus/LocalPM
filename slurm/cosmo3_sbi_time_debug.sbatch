#!/bin/bash
#SBATCH --job-name=hyppm-sbi-time
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-sbi-time-%j.out
# SAMPLING_RESULTS 9.116: does the score-compression SBI (cosmo3_sbi_score.py) fit and how fast is it on larger boxes at the 128^3 run's cell
# size (3.9 Mpc/h, k <= 0.3)? One arm per GPU, each alone on its device: 2 simulations + 20-iteration compressions (the second has no compile).
#   GPU 0: 256^3 / 1000 Mpc/h, 12 steps (THE GATE: the job's exit code)     GPU 1: 256^3, 2 steps
#   GPU 2: 384^3 / 1500 Mpc/h, 2 steps                                      GPU 3: 384^3, 12 steps (memory check)
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  arm() { ( export RES=$2 NP=$3; source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_sbi_env.sh; export CUDA_VISIBLE_DEVICES=$1 OM_END_TIME=$(( $(date +%s) + 1380 ))
            SB_RUN=tm${2}_np$3 SB_N=2 SB_CHECK=10,20 python cosmo3_sbi_score.py both 2>&1 | grep -E "\[sbi\]|RESOURCE_EXHAUSTED|Error" | cut -c1-400 | sed "s/^/[$2 np$3] /"
            [ -f /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_tm${2}_np$3/t_00001.npz ] ); }
  arm 0 256 12 & p0=$!; arm 1 256 2 & arm 2 384 2 & arm 3 384 12 & wait $p0; rc=$?; wait; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit $rc'
rc=$?; echo "done $(date) rc $rc"; exit $rc
