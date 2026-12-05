#!/bin/bash
#SBATCH --job-name=k2p
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2p-%j.out
# SAMPLING_RESULTS 9.179: the PYRAMID ANNEAL of the truth-free joint HMC (cosmo3_muse.py MU_J_PYR), self-mocks, K2 noise, no MAPs: 4 chains from prior
# draws, one per GPU, resumable (chain afterany). $PSCRATCH/hyppm_runs/jh128_logs/tpyr.sh is the per-chain launcher (LagrangianCA: DISCO-DJ imports).
#   sbatch --export=ALL,XRUN=k2p_self1000,DSEED=1000,PYR=3:40:50,2:65:1000000 slurm/cosmo3_k2p_1node.sbatch     (values with commas: via the environment)
: "${XRUN:?XRUN}"; export DSEED=${DSEED:-1000}
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 14400 )); END=$(( END_TS - 480 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): run $XRUN seed $DSEED schedule ${PYR:-default}"; rm -f /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_$XRUN/jhmc/chain_c*.lock
for i in 0 1 2 3; do $L/tpyr.sh $XRUN $i $END >> $L/${XRUN}_c$i.log 2>&1 & done; wait; echo "done $(date)"
