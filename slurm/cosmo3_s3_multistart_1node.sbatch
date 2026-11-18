#!/bin/bash
#SBATCH --job-name=hyppm-c3-s3multi
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-s3multi-%j.out
# SAMPLING_RESULTS 9.66 (user 2026-11-02: "submit further 4-hour jobs running multiple chains at different starts from the same sample at the field level"):
# four truth-free S3 field chains on ONE data sample, each from its own WF-CR start at its own Omega_m (seed 4242 + 100 CHAIN) + anneal + hold.
# Same physics as cosmo3_s3_field_1node.sbatch (calibrated ladder FoG widths, no PGD, coloured model-error noise, CAMB). Resubmitting with the same
# DATA / CHAINS resumes each chain from its state.
# Usage: sbatch --export=DATA=abacus,CHAINS=3:4:5:6,STARTS=0.24:0.30:0.33:0.40 slurm/cosmo3_s3_multistart_1node.sbatch   (DATA=abacus -> ph3001, tag s3free3001; DATA=mock -> the S3 self-mock, tag s3freemock5)
# 2026-11-03: the anneal is the coarse-to-fine ladder 4:15,3:25 (override ANNEAL=); the first local run used 4:8 (level 4 only), which left the truth-free chains 85k-160k in U above the true phases after 60 trajectories (SAMPLING_RESULTS 9.67)
set -uo pipefail
DATA=${DATA:-abacus}; CHAINS=${CHAINS:?}; STARTS=${STARTS:?}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST data $DATA chains $CHAINS starts $STARTS $(date)"
END=$(( $(date +%s) + 4*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_s3_env.sh; L=/global/u1/c/cjacobus/LocalPM/results
  export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_PREALLOCATE=false C3_CLEAR_CACHES=1
  export OM_NLEAP=10 OM_END_TIME='$END' OM_EPS_MAX=0.1 OM_EPS0=0.02 C3_MASS_FLOOR=3 C3_MASS_AT=15,30,60 C3_ADAPT=80 OM_ANNEAL=${ANNEAL:-4:15,3:25} C3_HOLD=20
  if [ '$DATA' = mock ]; then D=$R/abacus_heft_fixed_a1.0177/data_mocks3_s5_camb.npz; TG=s3freemock5; else D=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz; TG=s3free3001; fi
  IFS=: read -a C <<< "'$CHAINS'"; IFS=: read -a S <<< "'$STARTS'"
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g OM_DATA_FILE=$D OM_START_OM=${S[$g]} OM_TAG=$TG OM_CHAIN=${C[$g]} OM_SEED=${C[$g]} python cosmo3.py run >> $L/cosmo3-$TG-chain${C[$g]}.out 2>&1 &
  done; wait'
echo "done $(date)"
