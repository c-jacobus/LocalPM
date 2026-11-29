#!/bin/bash
#SBATCH --job-name=aba-ctl
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 03:20:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jdm-aba-control-%j.out
# SAMPLING_RESULTS 9.170: the CONTROL of the truth-free kernel test -- the original Abacus ph3001 chains (jdm2w_aba_L2) continued WITHOUT the kernel from the
# same states, one chain per GPU, the same length as the kernel continuation (jdm2w_aba_L2_Cmarg). Analysis: investigations/cosmo3_jdm_truthfree_kernel.py
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; END=$(( $(date +%s) + 3*3600 + 600 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"; rm -f /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jdm2w_aba_L2/jhmc/chain_c*.lock
for i in 0 1 2 3; do $L/node_chain.sh jdm2w_aba_L2 $i $i $END >> $L/jdm2w_aba_L2_c$i.log 2>&1 & done; wait; echo "done $(date)"
