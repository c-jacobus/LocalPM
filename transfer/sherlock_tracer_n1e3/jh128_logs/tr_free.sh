#!/bin/bash
# 9.186 TRUTH-FREE chain of the default tracer case (n 1e-3, b 0.3 sampled, Poisson pair): pyramid anneal 31.2 -> 15.6 Mpc/h cells from a tempered prior-scale
# phase start and a theta draw in the central quarter of the flat prior box (no MAP, no truth, no P(k) posterior). $1 = run, $2 = chain index, $3 = stop time (unix);
# 9.187 arms: TR_FREE=0 (bias held at TR_B), XBMARG=1 (with TR_FREE=0: bias marginalised analytically), XMYF=<fisher_gn.json> (calibrated theta mass; XMYFB=held|marg),
# XBMOVE=n (bias-amplitude Metropolis moves). env DSEED (mock, 1000), PYR (schedule), XGPU, XL, XWARM, CALDIR prefix (trp_calL<l>)
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source cosmo3_jh128_env.sh >/dev/null 2>&1
R=/pscratch/sd/c/cjacobus/hyppm_runs; export MU_RUN=$1 MU_J_DSEED=${DSEED:-1000} MU_J_NIT=900; JD=$R/cosmo3_muse_$1/jhmc; mkdir -p $JD
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_tracer_env.sh
C=${CALDIR:-$R/cosmo3_muse_trp_calL}; for f in cal.json cal2.json; do [ -f $JD/$f ] || cp ${C}2/jhmc/$f $JD/; done
export MU_J_PYR=${PYR:-3:40:50,2:50:1000000} MU_J_PYR_CAL=3:${C3:-${C}3/jhmc},2:${C}2/jhmc
export MU_J_NOMAP=1 MU_J_B=0 MU_J_INT=split MU_J_RESUME=1 MU_J_START=temper MU_J_LJIT=1 MU_J_CAL2=1 MU_J_SAMPLER=hmc MU_J_BOXSTART=${XBOX:-0.25} MU_J_HY_START=1 MU_J_HY_EQ=0 MU_J_TFREEZE=0 MU_J_TMOVE_T0=0 MU_J_REFLECT=1 MU_J_BMOVE=${XBMOVE:-0} MU_J_POISBMARG=${XBMARG:-0} MU_J_MY_FISH=${XMYF:-} MU_J_MY_FISH_B=${XMYFB:-marg}
export CUDA_VISIBLE_DEVICES=${XGPU:-$(( $2 % 4 ))} XLA_PYTHON_CLIENT_PREALLOCATE=false MU_J_SAVE=1 MU_J_L=${XL:-8} MU_J_EPS=0.05 MU_J_EPS_MAX=${XEPSMAX:-0.15} MU_J_WARM=${XWARM:-200} MU_J_NT=1000000 MU_J_TAG=c$2 MU_J_SEED=$(( ${DSEED:-1000} * 10 + $2 )) OM_END_TIME=$3
exec python cosmo3_muse.py jhmc
