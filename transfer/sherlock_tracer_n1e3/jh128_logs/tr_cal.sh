#!/bin/bash
# 9.183: phase masses (cal.json, cal2.json) of the tracer likelihood at the truth of self-mock 1000; $1 = run tag, $2 = GPU; TR_* from the environment
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source cosmo3_jh128_env.sh >/dev/null 2>&1
export MU_RUN=$1 MU_J_DSEED=${DSEED:-1000} MU_J_NIT=900
source cosmo3_jh_tracer_env.sh
export MU_J_NOMAP=1 MU_J_B=0 MU_J_START=truth MU_J_INT=split CUDA_VISIBLE_DEVICES=$2 XLA_PYTHON_CLIENT_PREALLOCATE=false MU_J_CAL2=0 MU_J_TAG=cal
mkdir -p /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_$MU_RUN/jhmc
python cosmo3_muse.py jcal && MU_J_CALMU=4 MU_J_TAG=calmu python cosmo3_muse.py jcal
