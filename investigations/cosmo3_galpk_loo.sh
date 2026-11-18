#!/bin/bash
# SAMPLING_RESULTS 9.83: leave-one-out Laplace of the debiased P(k)-only galaxy likelihood; args: TRACER GPU boxes
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh $1; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; G=$2; shift 2
for b in "$@"; do CUDA_VISIBLE_DEVICES=$G DM_LIKG=pk DM_PH=$b DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_PKCOV=$RR/galpkcov_${OM_TRACER_GAL}_k0.3_loo_$b.npz DM_LAPLACE_ONLY=1 DM_TAG=_pkloo python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Trace" | sed "s/.*sigma omega_m/sig om/; s/Newton step to the U minimum/|/" | sed "s/^/LOO-pk $OM_TRACER_GAL ph$b /" | cut -c1-170; done
