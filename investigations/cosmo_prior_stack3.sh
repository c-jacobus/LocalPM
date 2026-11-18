#!/bin/bash
# SAMPLING_RESULTS 9.53: the 4-box stack on the 9-parameter prior, started on its own boxes' posterior (k2w, k2mw)
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; B=$R/boxes/AbacusSummit_base
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 C3P_NS=60000 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_EMU=$F/emu_local2_d3.npz C3P_K2=1 C3P_PRIOR=$R/prior2_frozen_k0.3.json OM_SBI_KCUT=0.3 C3P_NEFF=256 C3P_BASEBOX=${B}_c000_ph000.npz,${B}_c000_ph001.npz,${B}_c000_ph002.npz,${B}_c000_ph003.npz
W(){ echo $F/chains_$1_c000p0_free_k0.3.npy,$F/chains_$1_c000p1_free_k0.3.npy,$F/chains_$1_c000p2_free_k0.3.npy,$F/chains_$1_c000p3_free_k0.3.npy; }
C3P_SUFFIX=_k2mgp C3P_START_PRIOR=1 C3P_MODERR=../results/cosmo_prior_moderr_k0.3.json nohup python cosmo3_pk.py infer c000all > ../results/cosmo-prior-k2mgp-c000all-k0.3.out 2>&1 &
C3P_SUFFIX=_k2mgw C3P_MODERR=../results/cosmo_prior_moderr_k0.3.json C3P_WARM=$(W k2mf) nohup python cosmo3_pk.py infer c000all > ../results/cosmo-prior-k2mgw-c000all-k0.3.out 2>&1 &
wait; date
