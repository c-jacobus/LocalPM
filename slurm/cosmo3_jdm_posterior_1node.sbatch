#!/bin/bash
#SBATCH --job-name=jdm-post
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jdm-post-%j.out
# SAMPLING_RESULTS 9.172: the posterior campaign -- the four truth-free chains of one data set continued, ONE CHAIN PER GPU (two per GPU halve the total
# throughput), ~250 trajectories per chain per job. SET = self<seed> (jdm2w_self_L2[_s<seed>]) | aba (Abacus ph3001) | abak (the same with the marginalised
# double Laplacian kernel). Chain: sbatch --dependency=afterany:<prev> --export=ALL,SET=... (never two of one SET at once).
# Convergence: python investigations/cosmo3_jdm_posterior_status.py
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; END=$(( $(date +%s) + 4*3600 - 600 ))
echo "job $SLURM_JOB_ID set ${SET:?SET} node $SLURM_JOB_NODELIST $(date)"
for i in 0 1 2 3; do $L/post_chain.sh $SET $i $i $END >> $L/post_${SET}_c$i.log 2>&1 & done; wait; echo "done $(date)"
