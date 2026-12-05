#!/bin/bash
# 9.163 invariance test: self-mock of seed $1 at the truth, chain started AT the truth (an exact posterior draw), no MAPs; $2 = GPU, $3 = stop time (unix).
# Extra switches from the environment (INV_RUN prefix, MU_J_TMOVE, OM_MF via INV_ENV).
cd /global/u1/c/cjacobus/LocalPM/investigations
source cosmo3_jh128_env.sh >/dev/null 2>&1
export MU_J_DSEED=$1 MU_J_NIT=900
source ${INV_ENV:-cosmo3_jh_dm_mf2w_L2_env.sh}
[ -n "${INV_NBAR:-}" ] && export OM_NBAR=$INV_NBAR; [ -n "${INV_K2:-}" ] && export OM_NOISE_K2=$INV_K2     # 9.173: the likelihood's noise model other than the env file's
export MU_RUN=${INV_RUN:-jdm2w_inv}_s$1; JD=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_$MU_RUN/jhmc; mkdir -p $JD
for f in cal.json cal2.json; do [ -f $JD/$f ] || cp ${INV_CAL:-/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jdm2w_self_L2/jhmc}/$f $JD/; done
export MU_J_HY_EQ_T=0 MU_J_NOMAP=1 MU_J_B=0 MU_J_INT=split MU_J_RESUME=1 MU_J_START=truth MU_J_LJIT=1 MU_J_CAL2=1 MU_J_SAMPLER=hmc MU_J_HY_START=1 MU_J_TMOVE_T0=0
export CUDA_VISIBLE_DEVICES=$2 XLA_PYTHON_CLIENT_PREALLOCATE=false MU_J_TAG=c0 MU_J_SEED=$(( $1 * 10 + 7 )) OM_END_TIME=$3 MU_J_L=${INV_L:-24} MU_J_EPS=${INV_EPS:-0.02} MU_J_WARM=${INV_WARM:-20} MU_J_NT=1000000
exec python cosmo3_muse.py jhmc
