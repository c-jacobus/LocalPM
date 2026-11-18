#!/bin/bash
#SBATCH --job-name=hyppm-c3p-tracer
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-pk-tracer-%j.out
# REALISTIC_HALO_MODEL 7.56 i (user 2026-11-01: "Run a P(k) only version of the posterior using S3 and Virial-kicked HEFT"): the
# 9.47 P(k)-only design (one sim per theta, 3-D Sobol, 12,000 sims) for a tracer: TRACER=vir (HEFT painted with the virial kick held at
# alpha 0.6, f_s 0.9) or TRACER=s3 (the collapse ladder, its own held per-level FoG). Four workers, one per GPU; then the data stage
# (self-mocks + Abacus summaries) and the emulator fit; the inference (`infer stackA216`, CPU) follows by hand (the S3 inference needs
# the K-channel generalisation of cosmo3_pk's quadratic form, see 7.56 i). Usage: sbatch --export=TRACER=vir slurm/cosmo3_pk_tracer_1node.sbatch
# TRACER=fogf (9.64): the 9.51 kernel HELD at FOGF_VALS="ln_sigma_p,beta,f_s" (its stack-B calibration), design dir cosmo3_pk_sat_fogf.
set -uo pipefail
TRACER=${TRACER:-vir}
echo "job $SLURM_JOB_ID: tracer $TRACER node $SLURM_JOB_NODELIST $(date)"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations
  source abacus_heft_chain_env.sh
  F=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; T='$TRACER'
  export OM_TAG=c3p OM_SEED=0 C3P_OUT=$F/cosmo3_pk_sat_$T C3P_CAMB=$F/cosmo3_pk_sat/camb_table.npz C3P_CAL=1.0177 OM_C3P_N=12000
  if [ "$T" = vir ]; then export C3P_VIR_FIXED=0.6,0.9; elif [ "$T" = vir5 ]; then export C3P_VIR5=1; elif [ "$T" = pgd ]; then export C3P_PGD=1; elif [ "$T" = fogf ]; then export C3P_FOG_FIXED=${FOGF_VALS:?set FOGF_VALS=ln_sigma_p,beta,f_s}; else export OM_TRACER=s3 OM_FOG_KERNEL=exact OM_BM_MU=0.82760,0.02551,0.30848,0.02776,1.21733,1.49926,0.22241 OM_BM_SD=0.5,0.5,0.5,0.5,0.5,0.5,0.5 OM_BM_MEAN1=0 OM_BM_FIX=; fi   # the ladder: 7 channels, the bias-marginal prior sized to them
  mkdir -p $C3P_OUT/boxes; cp -n $F/cosmo3_pk_sat_fog6/boxes/ph*.npz $C3P_OUT/boxes/ 2>/dev/null
  for W in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$W python cosmo3_pk.py sims $W 4 > $L/cosmo3-pk-$T-sims-w$W.out 2>&1 & done; wait
  CUDA_VISIBLE_DEVICES=0 python cosmo3_pk.py data > $L/cosmo3-pk-$T-data.out 2>&1
  JAX_PLATFORMS=cpu python cosmo3_pk.py fit > $L/cosmo3-pk-$T-fit.out 2>&1
  if [ "$T" != s3 ]; then for k in 0.2 0.3; do JAX_PLATFORMS=cpu OM_SBI_KCUT=$k C3P_FREE=1 python cosmo3_pk.py infer stackA216 > $L/cosmo3-pk-$T-infer-stackA216-k$k.out 2>&1; done; fi
  if [ "$T" = pgd ]; then for k in 0.2 0.3; do JAX_PLATFORMS=cpu OM_SBI_KCUT=$k C3P_FREE=1 python cosmo3_pk.py infer 3001 > $L/cosmo3-pk-pgd-infer-3001-k$k.out 2>&1 & JAX_PLATFORMS=cpu OM_SBI_KCUT=$k C3P_FREE=1 C3P_Y_FILE=$L/cosmo3_field_mockpgd5_y.npz python cosmo3_pk.py infer fieldmock5 > $L/cosmo3-pk-pgd-infer-fieldmock5-k$k.out 2>&1 & done; wait; fi'
echo "job $SLURM_JOB_ID done $(date)"
