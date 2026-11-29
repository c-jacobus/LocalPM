#!/bin/bash
#SBATCH --job-name=k2-inv
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2-inv-%j.out
# SAMPLING_RESULTS 9.174 / 9.175: invariance test of the joint sampler under the RECALIBRATED (K2) noise model. Self-mocks of seeds S0..S0+3 drawn with that
# noise, each chain STARTED AT THE TRUTH (an exact posterior draw), cosmology moves on from trajectory 0, masses = the ones run k2_self1000 measured.
# Resumable (afterany chains). Analysis: python investigations/cosmo3_jdm_invariance.py jdm2w_invK2
#   sbatch --export=ALL,S0=1000 slurm/cosmo3_k2_invariance_1node.sbatch
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; END=$(( $(date +%s) + 110*60 )); S0=${S0:-1000}
export INV_RUN=jdm2w_invK2 INV_ENV=/global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_k2_env.sh INV_CAL=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_k2_self1000/jhmc
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date) seeds $S0..$((S0+3))"; nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1
for i in 0 1 2 3; do s=$((S0+i)); rm -f /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_${INV_RUN}_s$s/jhmc/chain_c0.lock; $L/inv_chain.sh $s $i $END >> $L/${INV_RUN}_s$s.log 2>&1 & done; wait; echo "done $(date)"
