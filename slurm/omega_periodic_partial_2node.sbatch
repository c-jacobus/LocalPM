#!/bin/bash
#SBATCH --job-name=hyppm-omega-partial
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-periodic-partial-%j.out
# SAMPLING_RESULTS.md 9.21 / 9.24: the 9.20 fix on the periodic 128^3 box, one chain per GPU over 2 nodes; the chain script picks the
# forward, tracers and mock seeds (since 2026-10-27: split forward, seeds 5-8, HEFT + S3 truth starts). Resumable series:
# submit with afterany; each job stops 10 minutes before its limit. Logs results/omega-hmc-<tag>-chain<k>.out.
set -uo pipefail
END=$(( $(date +%s) + 4 * 3600 - 600 ))
echo "job $SLURM_JOB_ID: end $(date -d @$END) nodes $SLURM_JOB_NODELIST"
srun --ntasks=8 --ntasks-per-node=4 --gpus-per-node=4 --cpu-bind=cores --kill-on-bad-exit=0 \
     /global/u1/c/cjacobus/LocalPM/slurm/omega_periodic_partial_chain.sh $END
echo "job $SLURM_JOB_ID done"
