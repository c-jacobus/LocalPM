#!/bin/bash
# SAMPLING_RESULTS 9.83: fixed-phase galaxy P0/P2 preps; args: TRACER GPU boxes...
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh $1; G=$2; shift 2
for P in "$@"; do CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_KMAX=0.3 python cosmo3_dm_fixed.py galpk_prep 2>&1 | grep -E "galpk_prep\]|Error|Trace"; done
