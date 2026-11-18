#!/bin/bash
#SBATCH --job-name=hyppm-c3p-fixed
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 6:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-pk-fixedchain-%j.out
# SAMPLING_RESULTS 9.68 (user 2026-11-03, "retire the emulator, continue with the kernels"): fixed-phase P(k) Metropolis chains (cosmo3_pk.py fixedchain), the
# polynomial emulator retired: one forward per theta per box at each box's own whitened true phases, 12 boxes, k_max 0.3, coefficients and noise
# amplitude profiled jointly, the 64-draw FULL covariance (Hartlap-corrected) scaled per multipole by the empirical pull variance at the truth (9.68).
# GPU 0: HEFT with the 9.51 FoG kernel (ln sigma_p, beta, f_s) SAMPLED with theta, second seed;  GPU 1: HEFT with the kernel HELD at the stack-B
# calibration (the control for the covariance change);  GPU 2: the S3 ladder;  GPU 3: HEFT kernel sampled at k_max 0.2.
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 6*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source abacus_heft_chain_env.sh; F=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
  export OM_TAG=c3p OM_SEED=0 C3P_CAMB=$F/cosmo3_pk_sat/camb_table.npz C3P_CAL=1.0177 C3P_FS_BOXES=3000,3001,3002,3003,3004,3005,3007,3009,3011,3012,3013,3014
  export C3P_FC_REP=_rep64 C3P_FC_COV=full C3P_FC_N=20000 C3P_FC_END='$END'
  S3="OM_TRACER=s3 OM_FOG_KERNEL=exact OM_BM_MU=0.82760,0.02551,0.30848,0.02776,1.21733,1.49926,0.22241 OM_BM_SD=0.5,0.5,0.5,0.5,0.5,0.5,0.5 OM_BM_MEAN1=0 OM_BM_FIX= OM_C3P_N=5000"
  for d in fogf s3; do while [ $(ls $F/cosmo3_pk_sat_$d/fixedscan/ph*_rep64.npz 2>/dev/null | wc -l) -lt 12 ]; do sleep 60; done; done
  CUDA_VISIBLE_DEVICES=0 C3P_OUT=$F/cosmo3_pk_sat_fogf C3P_FOG6=1 C3P_FS_VARFAC=2.33,1.96 OM_SBI_KCUT=0.3 C3P_FC_TAG=kfree2 python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-kfree2.out 2>&1 &
  CUDA_VISIBLE_DEVICES=1 C3P_OUT=$F/cosmo3_pk_sat_fogf C3P_FOG_FIXED=1.6094,0.75,0.5 C3P_FS_VARFAC=2.33,1.96 OM_SBI_KCUT=0.3 C3P_FC_TAG=fogffull python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-fogffull.out 2>&1 &
  CUDA_VISIBLE_DEVICES=2 C3P_OUT=$F/cosmo3_pk_sat_s3 env $S3 C3P_FS_VARFAC=1.28,1.51 OM_SBI_KCUT=0.3 C3P_FC_TAG=s3full2 python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3full2.out 2>&1 &
  CUDA_VISIBLE_DEVICES=3 C3P_OUT=$F/cosmo3_pk_sat_fogf C3P_FOG6=1 C3P_FS_VARFAC=2.33,1.96 OM_SBI_KCUT=0.2 C3P_FC_TAG=kfree python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-kfree-k0.2.out 2>&1 &
  wait'
echo "done $(date)"
