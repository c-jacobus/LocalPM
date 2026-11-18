#!/bin/bash
# SAMPLING_RESULTS 9.53: blind tests, 9-parameter prior with the k^2 noise term ($1 = k2) and with the model-error covariance too ($1 = k2m); $2 = k_max list
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; B=$R/boxes/AbacusSummit_base; T=$1
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 C3P_NS=${NSTEPS:-30000} JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_EMU=${EMU_FILE:-$F/emu_local_d3.npz} C3P_K2=1 C3P_SUFFIX=_$T
run() { [[ $T == k2m* ]] && export C3P_MODERR=../results/cosmo_prior_moderr_k$3.json; C3P_PRIOR=$R/prior2_frozen_k$3.json OM_SBI_KCUT=$3 C3P_BASEBOX=$2 C3P_NEFF=$4 nohup python cosmo3_pk.py infer $1 > ../results/cosmo-prior-$T-$1-k$3.out 2>&1 & }
for k in $2; do
  for i in 0 1 2 3; do run c000p$i ${B}_c000_ph00$i.npz $k 64; done
  run c000all ${B}_c000_ph000.npz,${B}_c000_ph001.npz,${B}_c000_ph002.npz,${B}_c000_ph003.npz $k 256
  run hb1g $R/boxes/AbacusSummit_highbase_c000_ph100.npz $k 8; run c004 ${B}_c004_ph000.npz $k 64; run c113 ${B}_c113_ph000.npz $k 64; run c112 ${B}_c112_ph000.npz $k 64
done; wait; date
