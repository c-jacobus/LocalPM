#!/bin/bash
# SAMPLING_RESULTS 9.52: the blind tests with the calibrated prior, tag $1
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 C3P_NS=${3:-30000} JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_SUFFIX=_$1
L=../results/cosmo-prior-inf-$1; B=$R/boxes/AbacusSummit_base
run() { C3P_PRIOR=../results/cosmo_prior_k$3.json OM_SBI_KCUT=$3 C3P_BASEBOX=$2 C3P_NEFF=$4 nohup python cosmo3_pk.py infer $1 > $L-$1-k$3.out 2>&1 & }
for k in ${2:-0.3 0.2}; do
  for i in 0 1 2 3; do run c000p$i ${B}_c000_ph00$i.npz $k 64; done
  run c000all ${B}_c000_ph000.npz,${B}_c000_ph001.npz,${B}_c000_ph002.npz,${B}_c000_ph003.npz $k 256
  run c004 ${B}_c004_ph000.npz $k 64; run c113 ${B}_c113_ph000.npz $k 64; [ -f ${B}_c112_ph000.npz ] && run c112 ${B}_c112_ph000.npz $k 64
  for i in 0 1 2 3 4 5 6 7 8 9 10 11 12; do run mk$i $R/mockboxes/mock$i.npz $k 64; done
done; wait; date
