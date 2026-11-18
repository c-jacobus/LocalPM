#!/bin/bash
# SAMPLING_RESULTS 9.66 (user, 2026-11-02): S3 field chains in (omega_m, ln A_s, h) + phases with the ladder's own calibrated virial widths (no PGD) and the coloured model-error noise, CAMB.
# GPU 0 Abacus ph3001 from the true phases; GPU 1 Abacus truth-free (WF-CR at Omega_m 0.27, short anneal + hold); GPU 2 the S3 self-mock from the truth; GPU 3 self-mock truth-free.
# 40 GB A100s: the gradient needs ~35 GB of scratch + ~5 GB resident, so caches are cleared after setup and CUDA unified memory spills the excess to host (22 s per gradient, gradients exact: results/cosmo3-s3-gate-grad.out).
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source cosmo3_s3_env.sh; L=../results
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc TF_FORCE_UNIFIED_MEMORY=1 XLA_PYTHON_CLIENT_MEM_FRACTION=2.0 XLA_PYTHON_CLIENT_PREALLOCATE=false C3_CLEAR_CACHES=1
export OM_NLEAP=10 OM_END_TIME=$1 OM_EPS_MAX=0.1 OM_EPS0=0.02 C3_MASS_FLOOR=3 C3_MASS_AT=15,30,60 C3_ADAPT=80 OM_SEED=0
A=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz; K=$R/abacus_heft_fixed_a1.0177/data_mocks3_s5_camb.npz
CUDA_VISIBLE_DEVICES=0 OM_DATA_FILE=$A C3_START_TRUE=1 OM_TAG=s3true3001 OM_CHAIN=0 nohup python cosmo3.py run >> $L/cosmo3-s3true3001-chain0.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 OM_DATA_FILE=$A OM_START_OM=0.27 OM_ANNEAL=4:8 C3_HOLD=20 OM_TAG=s3free3001 OM_CHAIN=0 nohup python cosmo3.py run >> $L/cosmo3-s3free3001-chain0.out 2>&1 &
CUDA_VISIBLE_DEVICES=2 OM_DATA_FILE=$K C3_START_TRUE=1 OM_TAG=s3truemock5 OM_CHAIN=0 nohup python cosmo3.py run >> $L/cosmo3-s3truemock5-chain0.out 2>&1 &
CUDA_VISIBLE_DEVICES=3 OM_DATA_FILE=$K OM_START_OM=0.27 OM_ANNEAL=4:8 C3_HOLD=20 OM_TAG=s3freemock5 OM_CHAIN=0 nohup python cosmo3.py run >> $L/cosmo3-s3freemock5-chain0.out 2>&1 &
wait; date
