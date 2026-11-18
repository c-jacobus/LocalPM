#!/bin/bash
# SAMPLING_RESULTS 9.85: leave-one-out Laplace (debiased field likelihood, 30-box calibration) on GPU $1 for "tracer:box" items
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; G=$1; shift
for it in "$@"; do T=${it%%:*}; b=${it##*:}; ( source cosmo3_gal_env.sh $T; CUDA_VISIBLE_DEVICES=$G DM_PH=$b DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_${OM_TRACER_GAL}_n30.npz DM_BANDCOV=$RR/bandcovj_${OM_TRACER_GAL}30_k0.3_loo_$b.npz DM_BAND_DEBIAS=1 DM_LAPLACE_ONLY=1 DM_SET=_${OM_TRACER_GAL}30 DM_TAG=_loo30 python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error" | sed "s/.*U minimum/LOO $OM_TRACER_GAL ph$b:/" | cut -c1-110 ); done
