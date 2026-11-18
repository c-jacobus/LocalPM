#!/bin/bash
# local GPU 2 (2026-11-02 22:3x): Abacus truth-free from Omega_m 0.36, replacing the self-mock truth start (moved to batch job 60729417); oom_score_adj 1000 protects the running chains
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source cosmo3_s3_env.sh; L=../results
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc TF_FORCE_UNIFIED_MEMORY=1 XLA_PYTHON_CLIENT_MEM_FRACTION=2.0 XLA_PYTHON_CLIENT_PREALLOCATE=false C3_CLEAR_CACHES=1
export OM_NLEAP=10 OM_END_TIME=$1 OM_EPS_MAX=0.1 OM_EPS0=0.02 C3_MASS_FLOOR=3 C3_MASS_AT=15,30,60 C3_ADAPT=80 OM_SEED=0
echo 1000 > /proc/self/oom_score_adj
CUDA_VISIBLE_DEVICES=2 OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz OM_START_OM=0.36 OM_ANNEAL=4:8 C3_HOLD=20 OM_TAG=s3free3001 OM_CHAIN=2 OM_SEED=2 exec python cosmo3.py run >> $L/cosmo3-s3free3001-chain2.out 2>&1
