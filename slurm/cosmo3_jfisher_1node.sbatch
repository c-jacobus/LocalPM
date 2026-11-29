#!/bin/bash
#SBATCH --job-name=jfisher
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jfisher-%j.out
# SAMPLING_RESULTS 9.165: continue the phase-marginalised field Fisher solve (cosmo3_muse.py jfisher; one process per parameter, resumes from jfisher_<i>.npz).
# JF_SEED = the self-mock seed whose phases the Fisher is evaluated at (default 1000).
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; END=$(( $(date +%s) + 6600 ))
for i in 0 1 2; do $L/jfisher.sh $i $i $END >> $L/jfisher_${i}_batch.log 2>&1 & done; wait
