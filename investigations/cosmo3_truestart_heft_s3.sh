#!/bin/bash
# SAMPLING_RESULTS 9.67 (user, 2026-11-03: "continue with truth-start HEFT and S3 chains on abacus", fresh 80 GB node):
# GPUs 0-1: S3 truth-start chains 0-1 on Abacus ph3001 (9.67 setup: ladder FoG widths, coloured model-error noise, CAMB; no unified memory needed at 80 GB).
# GPUs 2-3: the four HEFT truth-start chains of 9.59 (truecamb3001, CAMB, mixture f_s 0.30, sigma 7) RESUMED from their state.npz, two per GPU.
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; R=/pscratch/sd/c/cjacobus/hyppm_runs; L=../results; END=$1
( source cosmo3_s3_env.sh
  export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_PREALLOCATE=false C3_CLEAR_CACHES=1
  export OM_NLEAP=10 OM_END_TIME=$END OM_EPS_MAX=0.1 OM_EPS0=0.02 C3_MASS_FLOOR=3 C3_MASS_AT=15,30,60 C3_ADAPT=80 OM_SEED=0 C3_START_TRUE=1 OM_TAG=s3true3001 OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz
  for C in 0 1; do CUDA_VISIBLE_DEVICES=$C OM_CHAIN=$C nohup python cosmo3.py run >> $L/cosmo3-s3true3001-chain$C.out 2>&1 & done; wait ) &
( source abacus_heft_chain_env.sh
  export XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false
  export OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_NLEAP=10 OM_END_TIME=$END OM_EPS_MAX=0.1 OM_EPS0=0.03 C3_MASS_FLOOR=3 C3_START_TRUE=1 C3_MASS_AT=25,50,100,150 C3_CAMB=$R/cosmo3_pk_sat/camb_table.npz OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb.npz OM_FS=0.30 OM_SIG=7 OM_SEED=0 OM_TAG=truecamb3001
  for C in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$(( 2 + C / 2 )) OM_CHAIN=$C nohup python cosmo3.py run >> $L/cosmo3-truecamb3001-chain$C.out 2>&1 & done; wait ) &
wait; date
