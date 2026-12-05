#!/bin/bash
#SBATCH --job-name=trc
#SBATCH -A cusp_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-trc-%j.out
# SAMPLING_RESULTS 9.183: the dense linear-Lagrangian-bias tracer (cosmo3_jh_tracer_env.sh; b 0.5, n 0.05, level 2, white shot noise), truth-started chains,
# resumed: Poisson self-mocks 1000-1003 (pC / pD = bias held / free), Abacus ph3000 tracer (aC3000 / aD3000;
# cosmo3_tracer_prep.py). Ten chains on four GPUs. Resumable (chain afterany).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; E=/global/u1/c/cjacobus/LocalPM/investigations; D=$R/cosmo3_sbi_tr128
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 180 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"; rm -f $R/cosmo3_muse_trc_*/jhmc/chain_c*.lock
export INV_ENV=$E/cosmo3_jh_tracer_env.sh INV_CAL=$R/cosmo3_muse_trc_cal/jhmc
export TR_POISSON=1 TR_B=0.3                              # 9.184: b = 0.3 (b = 0.5 clips 1.7% negative weights: a biased mock)
for i in 0 1 2 3; do sd=$((1000+i)); TR_FREE=0 INV_RUN=trc_pC $L/inv_chain.sh $sd $i $END >> $L/trc_pC_s$sd.log 2>&1 & TR_FREE=1 INV_RUN=trc_pD $L/inv_chain.sh $sd $i $END >> $L/trc_pD_s$sd.log 2>&1 & done
D=$R/cosmo3_sbi_tr128_b03; g=0; for fr in 0 1; do nm=$([ $fr = 1 ] && echo aD || echo aC); MU_J_DATA=$D/sim_03000.npz MU_J_STRUE=$D/strue_03000.npy TR_FREE=$fr INV_RUN=trc_${nm}3000 $L/inv_chain.sh 1000 $g $END >> $L/trc_${nm}3000.log 2>&1 & g=$((g+1)); done
wait; echo "done $(date)"
