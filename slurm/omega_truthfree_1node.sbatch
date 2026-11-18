#!/bin/bash
#SBATCH --job-name=hyppm-omega-tf
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-truthfree-%x-%j.out
# SAMPLING_RESULTS 9.27: four truth-free joint chains, one per GPU (omega_truthfree_task.sh). Args: SET (A | B | C | D). A resumable
# series per SET (afterany); a chain belongs to exactly one SET, so no chain is ever written by two jobs. Stops 10 min before the limit.
set -uo pipefail
case "${1:?SET}" in
  A) S=(s3:jt128s3split:0:0 s3:jt128s3split:2:0 s3:mss3_s5:0:5 s3:mss3_s5:2:5) ;;       # S3 seeds 0, 5 from both sides
  B) S=(s3:mss3_s6:0:6 s3:mss3_s6:2:6 s3:mss3_s7:0:7 s3:mss3_s8:0:8) ;;               # S3 seed 6 both sides, 7 / 8 from below
  C) S=(heft:msh_s5:2:5 heft:msh_s6:0:6 heft:msh_s7:2:7 heft:msh_s8:2:8) ;;           # HEFT seed 5 from above (c0 gate-stopped 2026-10-29), 6 below, 7-8 above
  D) S=(s3:mss3_s7:2:7 s3:mss3_s8:2:8 s3:mss3_s1:0:1 s3:mss3_s1:2:1) ;;               # S3 seeds 7 / 8 from above, seed 1 both sides
  *) echo "unknown SET $1"; exit 2 ;;
esac
END=$(( $(date +%s) + 4 * 3600 - 600 ))
echo "job $SLURM_JOB_ID set $1: end $(date -d @$END) node $SLURM_JOB_NODELIST: ${S[*]}"
# 2026-10-29: ONE srun task that starts the four chains itself, each pinned by CUDA_VISIBLE_DEVICES. On ONE node,
# `srun --ntasks=4 --gpus-per-node=4` asked Slurm for gpu:per_task:4, failed ("Not enough gres to bind 4 per task"), bound every
# task to the first device, and tasks 1-3 died with CUDA_ERROR_NO_DEVICE: jobs 60470417 / 20 / 29 / 36 ran 1 chain of 4.
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  for i in 0 1 2 3; do SLURM_LOCALID=$i SLURM_PROCID=$i /global/u1/c/cjacobus/LocalPM/slurm/omega_truthfree_task.sh "$@" & done; wait' \
  _ $END "${S[@]}"
echo "job $SLURM_JOB_ID done"
