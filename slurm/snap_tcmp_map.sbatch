#!/bin/bash
#SBATCH --job-name=hyppm-tcmp
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 07:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/snap-tcmp-map-%j.out
# REALISTIC_HALO_MODEL.md 7.47: one arm of the MATCHED snapshot MAP comparison, HEFT + FoG vs the S3 collapse tracer, on the same
# Abacus LRG cube data with the same driver, schedule and seed (env: $PSCRATCH/snap_tcmp_env.sh). Round 3's r3fz schedule:
# 50 scheduled iterations + 14 settle, LA_STOCH_MAP with the tracer's own true-IC s(k) (snapshot_halo_post.py stoch), then the
# MAP's fields (snapshot_halo_post.py fields).    sbatch snap_tcmp_map.sbatch heft|s3
set -uo pipefail
TR=$1
source /pscratch/sd/c/cjacobus/snap_tcmp_env.sh $TR || exit 1
export CUDA_VISIBLE_DEVICES=0,1,2 LH_NDEV=3
export LA_STOCH_MAP=1 LA_STOCH_NOISE=/global/u1/c/cjacobus/LocalPM/results/tracer_stoch_tcmp_${TR}_trueIC.json
[ -f $LA_STOCH_NOISE ] || { echo "missing $LA_STOCH_NOISE (run snapshot_halo_post.py stoch tcmp_${TR}_trueIC first)"; exit 1; }
export LA_SCHED_ITERS=50 LA_ITERS=64 LA_END_TIME=$((SLURM_JOB_END_TIME - 1200))
cd /global/u1/c/cjacobus/LocalPM/investigations
python snapshot_halo_map.py run 128 32 tcmp_${TR}
echo "[tcmp] MAP rc $? $(date)"
python snapshot_halo_post.py fields tcmp_${TR}
echo "[tcmp] fields rc $? $(date)"
