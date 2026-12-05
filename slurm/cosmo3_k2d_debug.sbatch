#!/bin/bash
#SBATCH --job-name=k2d
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2d-%j.out
# SAMPLING_RESULTS 9.180: the DRAG move (MU_J_DRAG = scale:steps:count), four settings from the same equilibrated level-2 state (k2pn_b c0, t 280, self-mock 1000);
# short HMC trajectories (XL 2) between drags. env DRAGS = four settings, comma separated. Resumable.
set -uo pipefail
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 150 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date) drags ${DRAGS:=0.1:48:3,0.1:144:1,0.3:144:1,0.03:48:3}"; rm -f $R/cosmo3_muse_k2d_*/jhmc/chain_c*.lock
export PYR=2:65:1000000 DSEED=1000 XL=${XL:-2}; IFS=, read -r -a D <<< "$DRAGS"; i=0
for a in a b c d; do XGPU=$i MU_J_DRAG=${D[$i]} $L/tpyr.sh k2d_$a 0 $END >> $L/k2d_${a}_c0.log 2>&1 & i=$(( i + 1 )); done
wait; grep -h "^\[drag\]" $L/k2d_?_c0.log | cut -c1-200; echo "done $(date)"
