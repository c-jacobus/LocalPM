#!/bin/bash
# relaunch of the GPU 0 chain of cosmo3_s3_chains.sh after the host OOM killer took it (4 x unified-memory spill > 251 GB host RAM): smaller pool, and oom_score_adj 1000 so a repeat kills this one, not a running chain
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source cosmo3_s3_env.sh; L=../results
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc TF_FORCE_UNIFIED_MEMORY=1 XLA_PYTHON_CLIENT_MEM_FRACTION=1.5 XLA_PYTHON_CLIENT_PREALLOCATE=false C3_CLEAR_CACHES=1
export OM_NLEAP=10 OM_END_TIME=$1 OM_EPS_MAX=0.1 OM_EPS0=0.02 C3_MASS_FLOOR=3 C3_MASS_AT=15,30,60 C3_ADAPT=80 OM_SEED=0
echo 1000 > /proc/self/oom_score_adj
CUDA_VISIBLE_DEVICES=0 OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz C3_START_TRUE=1 OM_TAG=s3true3001 OM_CHAIN=0 exec python cosmo3.py run >> $L/cosmo3-s3true3001-chain0.out 2>&1
