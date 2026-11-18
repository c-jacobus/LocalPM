#!/bin/bash
# SAMPLING_RESULTS 9.54: the 4-box stack as the prior covariance grows x4, x16, with and without M: where do the data alone pull sigma_8?
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; B=$R/boxes/AbacusSummit_base
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_EMU=$F/emu_local2_d3.npz C3P_K2=1 C3P_START_PRIOR=1 OM_SBI_KCUT=0.3 C3P_NS=60000 C3P_NEFF=256 C3P_BASEBOX=${B}_c000_ph000.npz,${B}_c000_ph001.npz,${B}_c000_ph002.npz,${B}_c000_ph003.npz
for s in 4 16; do
  C3P_PRIOR=$R/prior2_x${s}_k0.3.json C3P_SUFFIX=_pN$s nohup python cosmo3_pk.py infer c000all > ../results/cosmo-prior-pN$s-c000all-k0.3.out 2>&1 &
  C3P_PRIOR=$R/prior2_x${s}_k0.3.json C3P_SUFFIX=_pM$s C3P_MODERR=../results/cosmo_prior_moderr_k0.3.json nohup python cosmo3_pk.py infer c000all > ../results/cosmo-prior-pM$s-c000all-k0.3.out 2>&1 &
done; wait; date
