#!/bin/bash
#SBATCH --job-name=hyppm-omega-s3bm
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-s3bm-%j.out
# SAMPLING_RESULTS 9.36 (user 2026-10-29: "now run the S3 bias marginalization with physical priors"): S3 mock seed 5 (held-c truth-free
# chains converged from both sides at 0.344, 9.35), the 7 S3 coefficients marginalised analytically (OM_BIAS_MARG=1) with a PHYSICAL prior
# centred on the calibrated c3, sd ~5x the data's own posterior sd at the true phases (gate J2, results/gate_omega_bias_marg_s3_s0.json).
# GPU 0 / 1: the Fisher-identity Omega_m score (tiscore2) at 0.3175 / 0.40; GPU 2 / 3: truth-free chains from 0.2708 / 0.4144 (hold 200-400).
# One srun task starting four processes (the 1-node per-task GPU binding fails: 9.35).
set -uo pipefail
END=$(( $(date +%s) + 6 * 3600 - 600 ))
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
echo "job $SLURM_JOB_ID: end $(date -d @$END) node $SLURM_JOB_NODELIST"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
  cd /global/u1/c/cjacobus/LocalPM/investigations
  END='$END' R='$R' L='$L'
  B="OM_FORWARD=split OM_BIAS_MARG=1 OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_PARAM=partial OM_TRACER=s3 OM_FOG_KERNEL=exact \
     OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_PAINT_CHUNK=1048576 OM_LIK_GPYR=2 OM_FISHER=$R/omega_fisher_per128_s3x_g2.npy OM_LO=0.1 OM_HI=0.7 \
     OM_SEED=5 OM_NOISE_SEED=12350 OM_BM_SD=0.25,0.25,0.4,0.3,0.35,0.6,0.1 OM_NLEAP=20 OM_END_TIME=$END"
  CH="OM_MASS_FISHER=1 OM_RELEASE_GATE=1 OM_RELEASE_GATE_NSIG=5 OM_STEIN=1 OM_MW_MIN=3000 OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=200 \
      OM_HOLD_MAX=400 OM_HOLD_WIN=50 OM_ADAPT_AFTER=40 OM_SHEAR_REFRESH=0 OM_INTERWEAVE=0 OM_EPS0=0.003 OM_EPS_MAX=0.1 OM_FRAME_EVERY=100000 \
      OM_SNAP_EVERY=10 OM_ITERS=1000000 OM_START=wfcr_pcg OM_START_LO=0.22 OM_START_HI=0.43"
  CUDA_VISIBLE_DEVICES=0 env $B OM_TAG=ti2p3_s5 OM_CHAIN=0 OM_TI_OM=0.3175 OM_TI_NTRAJ=2000 OM_TI_ADAPT=40 python omega_hmc_open.py tiscore2 > $L/omega-ti2-ti2p3_s5-0.3175.out 2>&1 &
  CUDA_VISIBLE_DEVICES=1 env $B OM_TAG=ti2p3_s5 OM_CHAIN=0 OM_TI_OM=0.40 OM_TI_NTRAJ=2000 OM_TI_ADAPT=40 python omega_hmc_open.py tiscore2 > $L/omega-ti2-ti2p3_s5-0.40.out 2>&1 &
  CUDA_VISIBLE_DEVICES=2 env $B $CH OM_TAG=ms3bp_s5 OM_CHAIN=0 python omega_hmc_open.py run >> $L/omega-hmc-ms3bp_s5-chain0.out 2>&1 &
  CUDA_VISIBLE_DEVICES=3 env $B $CH OM_TAG=ms3bp_s5 OM_CHAIN=2 python omega_hmc_open.py run >> $L/omega-hmc-ms3bp_s5-chain2.out 2>&1 &
  wait'
echo "job $SLURM_JOB_ID done $(date)"
