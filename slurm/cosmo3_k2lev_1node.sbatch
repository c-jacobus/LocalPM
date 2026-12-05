#!/bin/bash
#SBATCH --job-name=k2lev
#SBATCH -A cusp_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2lev-%j.out
# SAMPLING_RESULTS 9.181: field chains at pyramid levels 1 / 0 (7.8 / 3.9 Mpc/h) on self-mock 1000 for the per-smoothing Fisher comparison: one truth-started
# continuation (jdm2w_invLev<l>_s1000) and one truth-free single-stage anneal (k2pL<l>) per level, one GPU each. Resumable (chain afterany).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; E=/global/u1/c/cjacobus/LocalPM/investigations
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 180 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"; rm -f $R/cosmo3_muse_{jdm2w_invLev?_s1000,k2pL?}/jhmc/chain_c*.lock
for l in 1 0; do
  INV_ENV=$E/cosmo3_jh_dm_lev${l}_audit_env.sh INV_RUN=jdm2w_invLev$l INV_CAL=$R/cosmo3_muse_jdm2w_calLev$l/jhmc $L/inv_chain.sh 1000 $((1 - l)) $END >> $L/invLev${l}_s1000_cont.log 2>&1 &
  PYR=$l:65:1000000 DSEED=1000 XGPU=$((3 - l)) $L/tpyr.sh k2pL$l 0 $END >> $L/k2pL${l}_c0.log 2>&1 &
done
wait; echo "done $(date)"
