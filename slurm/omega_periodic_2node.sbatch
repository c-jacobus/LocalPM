#!/bin/bash
#SBATCH --job-name=hyppm-omega-per
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-periodic-%j.out
# SAMPLING_RESULTS.md 9.11: 8 independent joint (Omega_m, phases) chains, one per GPU over 2 nodes, on the largest
# fully observed periodic box that fits one 40 GB A100. Resumable: submit as a series (afterany); each job stops
# 10 minutes before its limit. Args: RES TAG [CG_ITERS].
set -uo pipefail
RES=${1:-$(cat /pscratch/sd/c/cjacobus/hyppm_runs/omega_periodic_res.txt)}; TAG=${2:-per$RES}; CGI=${3:-100}
END=$(( $(date +%s) + 4 * 3600 - 600 ))
echo "job $SLURM_JOB_ID: RES $RES tag $TAG end $(date -d @$END) nodes $SLURM_JOB_NODELIST"
srun --ntasks=8 --ntasks-per-node=4 --gpus-per-node=4 --cpu-bind=cores \
     /global/u1/c/cjacobus/LocalPM/slurm/omega_periodic_chain.sh $RES $TAG $END $CGI
echo "job $SLURM_JOB_ID done"
