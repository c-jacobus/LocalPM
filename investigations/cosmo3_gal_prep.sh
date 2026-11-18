#!/bin/bash
# SAMPLING_RESULTS 9.81: galaxy pass 1 / 2 on boxes; args: TRACER MODE(galprep|galcal) GPU boxes...
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh $1; M_=$2; G=$3; shift 3
for P in "$@"; do CUDA_VISIBLE_DEVICES=$G DM_PH=$P python cosmo3_dm_fixed.py $M_ 2>&1 | grep -E "galprep\]|galcal\]|Error|Trace"; done
