#!/bin/bash
# SAMPLING_RESULTS 9.53: how much of the posterior is the prior: the same targets with the prior covariance times 2 and 4, corrected emulator
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; B=$R/boxes/AbacusSummit_base
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 C3P_NS=30000 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_EMU=$F/emu_local_d3.npz
run() { C3P_SUFFIX=_s$5 C3P_PRIOR=$R/prior_scaled_x$5_k$3.json OM_SBI_KCUT=$3 C3P_BASEBOX=$2 C3P_NEFF=$4 nohup python cosmo3_pk.py infer $1 > ../results/cosmo-prior-s$5-$1-k$3.out 2>&1 & }
for s in 2 4; do for k in 0.3 0.2; do
  run c000all ${B}_c000_ph000.npz,${B}_c000_ph001.npz,${B}_c000_ph002.npz,${B}_c000_ph003.npz $k 256 $s
  run hb1g $R/boxes/AbacusSummit_highbase_c000_ph100.npz $k 8 $s
  run c004 ${B}_c004_ph000.npz $k 64 $s; run c113 ${B}_c113_ph000.npz $k 64 $s; run c112 ${B}_c112_ph000.npz $k 64 $s
done; done; wait; date
