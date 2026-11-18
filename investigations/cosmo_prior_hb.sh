#!/bin/bash
# SAMPLING_RESULTS 9.52: the continuous periodic 1 Gpc/h box (highbase_c000_ph100, N_eff 8), calibrated prior
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 C3P_NS=30000 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_SUFFIX=_${1:-final}
for k in 0.3 0.2; do C3P_PRIOR=../results/cosmo_prior_k$k.json OM_SBI_KCUT=$k C3P_BASEBOX=$R/boxes/AbacusSummit_highbase_c000_ph100.npz C3P_NEFF=8 nohup python cosmo3_pk.py infer hb1g > ../results/cosmo-prior-inf-${1:-final}-hb1g-k$k.out 2>&1 & done; wait
