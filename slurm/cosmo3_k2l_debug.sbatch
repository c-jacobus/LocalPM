#!/bin/bash
#SBATCH --job-name=k2l
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2l-%j.out
# SAMPLING_RESULTS 9.180: trajectory length L = 24 / 96 / 192 / 384 (jittered 0.5-1.5 x) from the same equilibrated level-2 state (k2pn_b c0, t 280), equal
# wall time: judged on the PHASES' displacement per gradient (1 - r with the start state per k band), not on theta. Resumable.
set -uo pipefail
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 120 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"; rm -f $R/cosmo3_muse_k2l_*/jhmc/chain_c*.lock; export PYR=2:65:1000000 DSEED=1000; i=0
for a in 24 96 192 384; do XGPU=$i XL=$a $L/tpyr.sh k2l_$a 0 $END >> $L/k2l_${a}_c0.log 2>&1 & i=$(( i + 1 )); done
wait; echo "done $(date)"
