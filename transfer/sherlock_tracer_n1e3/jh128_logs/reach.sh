#!/bin/bash
# 9.175 reach diagnostic of the cosmology-only move at a saved chain state (no file is written): $1 = run, $2 = chain tag, $3 = GPU, $4 = truth|free
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source cosmo3_jh128_env.sh >/dev/null 2>&1
export MU_RUN=$1 MU_J_DSEED=${DSEED:-1000} MU_J_NIT=900
source ${REACH_ENV:-/global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_k2_env.sh}
export MU_J_INT=split MU_J_RESUME=1 MU_J_LJIT=1 MU_J_CAL2=1 MU_J_SAMPLER=hmc MU_J_TMOVE_T0=0 MU_J_REACH=1 MU_J_HY_EQ=0
if [ "$4" = truth ]; then export MU_J_NOMAP=1 MU_J_B=0 MU_J_START=truth MU_J_REACH_MAPS=${MU_J_REACH_MAPS:-v0,v2}; else export MU_J_B=1 MU_J_START=warm; fi
export CUDA_VISIBLE_DEVICES=$3 XLA_PYTHON_CLIENT_PREALLOCATE=false MU_J_TAG=$2 MU_J_SEED=7 MU_J_L=24 MU_J_WARM=0 MU_J_NT=1
exec python cosmo3_muse.py jhmc
