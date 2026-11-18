#!/bin/bash
# SAMPLING_RESULTS 9.81: held-out Laplace steps of the debiased galaxy likelihood; args: TRACER GPU K "box:shrink ..."
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh $1; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; G=$2; K=$3; shift 3
for bs in "$@"; do b=${bs%%:*}; l=${bs##*:}; CUDA_VISIBLE_DEVICES=$G DM_PH=$b DM_KMAX=$K DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_${OM_TRACER_GAL}_n11.npz DM_BANDCOV=$RR/bandcovj_${OM_TRACER_GAL}_k${K}_loo_${b}_sh$l.npz DM_BAND_DEBIAS=1 DM_LAPLACE_ONLY=1 DM_TAG=_loo_sh$l python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Trace" | sed "s/.*U minimum/ph$b shrink $l:/" | cut -c1-110; done
