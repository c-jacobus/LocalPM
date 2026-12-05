#!/bin/bash
#SBATCH --job-name=k2r
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2r-%j.out
# SAMPLING_RESULTS 9.180: A/B of the joint HMC's COORDINATES from the same equilibrated level-2 states (k2pn_b c0 / c2 at t 280, self-mock 1000):
#   k2r_plain c0   s = r                              (control)
#   k2r_cg c0, c2  s = r + sum_j y_j x_j,  x_j = H_ss^-1 (-H_s,yj) by Gauss-Newton PCG at the truth state (120 its; fishK2_s1000/resp_j.npy)
#   k2r_nocg c0    the same with x_j = M^-1 (-H_s,yj) (shell mass, no CG)
# States were converted (r' = r - sum_j y_j x_j); the theta mass is re-measured at the resumed state in each arm's coordinates. Resumable.
set -uo pipefail
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 150 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"; rm -f $R/cosmo3_muse_k2r_*/jhmc/chain_c*.lock
export PYR=2:65:1000000 DSEED=1000
XGPU=0 $L/tpyr.sh k2r_plain 0 $END >> $L/k2r_plain_c0.log 2>&1 &
XGPU=1 MU_J_RESP_LOAD=$R/cosmo3_muse_jdm2w_fishK2_s1000/jhmc $L/tpyr.sh k2r_cg 0 $END >> $L/k2r_cg_c0.log 2>&1 &
XGPU=2 MU_J_RESP_LOAD=$R/cosmo3_muse_jdm2w_fishK2_s1000/jhmc $L/tpyr.sh k2r_cg 2 $END >> $L/k2r_cg_c2.log 2>&1 &
XGPU=3 MU_J_RESP_LOAD=$R/k2r_resp_nocg $L/tpyr.sh k2r_nocg 0 $END >> $L/k2r_nocg_c0.log 2>&1 &
wait; echo "done $(date)"
