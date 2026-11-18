#!/bin/bash
#SBATCH --job-name=hyppm-c3p-s3w
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 6:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-pk-fixedchain-s3w-%j.out
# SAMPLING_RESULTS 9.68 (user 2026-11-03, "what about S3 with HOD parameters marginalized?"): fixed-phase P(k) Metropolis chains of the S3 ladder with its
# per-level satellite LOS widths SAMPLED with theta (C3P_S3W=1: width_l = calibrated_l x exp(w0 + w1 (l - 8.5)/4.5), flat in |w| <= 0.7), the occupation
# hats (6) + matter profiled as before; 12 boxes, the 64-draw full covariance x the empirical per-multipole factors (1.28, 1.51).
# GPU 0 / 1: k_max 0.3, two seeds from the calibration (w = 0);  GPU 2: k_max 0.3 from w0 = +0.4 (mixing check);  GPU 3: k_max 0.2.
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 6*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source abacus_heft_chain_env.sh; F=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
  export OM_TAG=c3p OM_SEED=0 C3P_CAMB=$F/cosmo3_pk_sat/camb_table.npz C3P_CAL=1.0177 C3P_FS_BOXES=3000,3001,3002,3003,3004,3005,3007,3009,3011,3012,3013,3014
  export C3P_OUT=$F/cosmo3_pk_sat_s3 OM_TRACER=s3 OM_FOG_KERNEL=exact OM_BM_MU=0.82760,0.02551,0.30848,0.02776,1.21733,1.49926,0.22241 OM_BM_SD=0.5,0.5,0.5,0.5,0.5,0.5,0.5 OM_BM_MEAN1=0 OM_BM_FIX= OM_C3P_N=5000
  export C3P_S3W=1 C3P_FC_REP=_rep64 C3P_FC_COV=full C3P_FS_VARFAC=1.28,1.51 C3P_FC_N=20000 C3P_FC_END='$END'
  while [ $(ls $F/cosmo3_pk_sat_s3/fixedscan/ph*_rep64.npz 2>/dev/null | wc -l) -lt 12 ]; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 OM_SBI_KCUT=0.3 C3P_FC_TAG=s3w python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3w.out 2>&1 &
  CUDA_VISIBLE_DEVICES=1 OM_SBI_KCUT=0.3 C3P_FC_TAG=s3w2 python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3w2.out 2>&1 &
  CUDA_VISIBLE_DEVICES=2 OM_SBI_KCUT=0.3 C3P_FC_TAG=s3w3 C3P_FC_KSTART=0.4,0 python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3w3.out 2>&1 &
  CUDA_VISIBLE_DEVICES=3 OM_SBI_KCUT=0.2 C3P_FC_TAG=s3w python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3w-k0.2.out 2>&1 &
  wait'
echo "done $(date)"
