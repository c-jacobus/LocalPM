#!/bin/bash
#SBATCH --job-name=hyppm-c3p-phys
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 6:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-pk-fixedchain-phys-%j.out
# SAMPLING_RESULTS 9.68 (user 2026-11-03, "physical priors on all of these terms: not negative, within the range allowed by the cosmological prior"):
# fixed-phase P(k) chains with PHYSICAL priors. S3: every occupation coefficient >= 0 (C3P_POS=1) under the field chains' 9.38 widths, with the
# per-level satellite widths SAMPLED (C3P_S3W=1) or held; HEFT: the 9.51 kernel sampled under the 9.52 prior calibrated on 26 Abacus cosmologies
# (C3P_PRIOR_COSMO, eta | phi plane + scatter), k_max 0.3, 12 boxes, the 64-draw full covariance x the empirical per-multipole factors.
# GPU 0 / 1: S3 widths sampled + positive, two seeds;  GPU 2: HEFT kernel sampled + 9.52 prior;  GPU 3: S3 widths HELD + positive (control).
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 6*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source abacus_heft_chain_env.sh; F=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
  export OM_TAG=c3p OM_SEED=0 C3P_CAMB=$F/cosmo3_pk_sat/camb_table.npz C3P_CAL=1.0177 C3P_FS_BOXES=3000,3001,3002,3003,3004,3005,3007,3009,3011,3012,3013,3014
  export C3P_FC_REP=_rep64 C3P_FC_COV=full C3P_FC_N=20000 C3P_FC_END='$END' OM_SBI_KCUT=0.3
  S3="C3P_OUT=$F/cosmo3_pk_sat_s3 OM_TRACER=s3 OM_FOG_KERNEL=exact OM_BM_MU=0.82760,0.02551,0.30848,0.02776,1.21733,1.49926,0.22241 OM_BM_SD=0.5,0.5,0.5,0.5,0.5,0.5,0.5 OM_BM_MEAN1=0 OM_BM_FIX= OM_C3P_N=5000 C3P_FS_VARFAC=1.28,1.51 C3P_POS=1 C3P_PRIOR_SD=0.25,0.25,0.4,0.3,0.35,0.6"
  for d in fogf s3; do while [ $(ls $F/cosmo3_pk_sat_$d/fixedscan/ph*_rep64.npz 2>/dev/null | wc -l) -lt 12 ]; do sleep 60; done; done
  CUDA_VISIBLE_DEVICES=0 env $S3 C3P_S3W=1 C3P_FC_TAG=s3wpos python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3wpos.out 2>&1 &
  CUDA_VISIBLE_DEVICES=1 env $S3 C3P_S3W=1 C3P_FC_TAG=s3wpos2 python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3wpos2.out 2>&1 &
  CUDA_VISIBLE_DEVICES=2 C3P_OUT=$F/cosmo3_pk_sat_fogf C3P_FOG6=1 C3P_FS_VARFAC=2.33,1.96 C3P_PRIOR_COSMO=$L/cosmo_prior2_k0.3.json C3P_FC_TAG=kfreecp python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-kfreecp.out 2>&1 &
  CUDA_VISIBLE_DEVICES=3 env $S3 C3P_FC_TAG=s3pos python cosmo3_pk.py fixedchain > $L/cosmo3-pk-fixedchain-s3pos.out 2>&1 &
  wait'
echo "done $(date)"
