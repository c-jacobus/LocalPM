#!/bin/bash
#SBATCH --job-name=hyppm-c3-s3field
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 12:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-s3field-%j.out
# SAMPLING_RESULTS 9.66 (user 2026-11-02): S3 field chains in (omega_m, ln A_s, h) + phases, the ladder's own calibrated virial widths (no PGD), coloured model-error noise, CAMB.
# The truth-start chains do not fit the 40 GB jupyter node (4 x unified-memory spill > host RAM), so they run here on 80 GB A100s with no spill.
# GPU 0 Abacus ph3001 truth start; GPU 1 self-mock truth start; GPU 2 self-mock truth-free from Omega_m 0.36; GPU 3 Abacus truth-free from 0.27, second chain.
# Chains resume from their state under the same OM_TAG / OM_CHAIN if resubmitted.
# 2026-11-03: the anneal is the coarse-to-fine ladder 4:15,3:25 (override ANNEAL=); the first local run used 4:8 (level 4 only), which left the truth-free chains 85k-160k in U above the true phases after 60 trajectories (SAMPLING_RESULTS 9.67)
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 12*3600 - 1200 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_s3_env.sh; L=/global/u1/c/cjacobus/LocalPM/results
  export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_PREALLOCATE=false C3_CLEAR_CACHES=1
  export OM_NLEAP=10 OM_END_TIME='$END' OM_EPS_MAX=0.1 OM_EPS0=0.02 C3_MASS_FLOOR=3 C3_MASS_AT=15,30,60 C3_ADAPT=80 OM_SEED=0
  A=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz; K=$R/abacus_heft_fixed_a1.0177/data_mocks3_s5_camb.npz
  CUDA_VISIBLE_DEVICES=0 OM_DATA_FILE=$A C3_START_TRUE=1 OM_TAG=s3true3001b OM_CHAIN=0 python cosmo3.py run >> $L/cosmo3-s3true3001b-chain0.out 2>&1 &
  CUDA_VISIBLE_DEVICES=1 OM_DATA_FILE=$K C3_START_TRUE=1 OM_TAG=s3truemock5b OM_CHAIN=0 python cosmo3.py run >> $L/cosmo3-s3truemock5b-chain0.out 2>&1 &
  CUDA_VISIBLE_DEVICES=2 OM_DATA_FILE=$K OM_START_OM=0.36 OM_ANNEAL=${ANNEAL:-4:15,3:25} C3_HOLD=20 OM_TAG=s3freemock5 OM_CHAIN=1 OM_SEED=1 python cosmo3.py run >> $L/cosmo3-s3freemock5-chain1.out 2>&1 &
  CUDA_VISIBLE_DEVICES=3 OM_DATA_FILE=$A OM_START_OM=0.27 OM_ANNEAL=${ANNEAL:-4:15,3:25} C3_HOLD=20 OM_TAG=s3free3001 OM_CHAIN=1 OM_SEED=1 python cosmo3.py run >> $L/cosmo3-s3free3001-chain1.out 2>&1 &
  wait'
echo "done $(date)"
