#!/bin/bash
# SAMPLING_RESULTS 9.72: the four fixed-phase DM chains (Abacus / self-mock x field / P(k)) at DM_KMAX, one per GPU. Usage: ./cosmo3_dm_chains.sh END_EPOCH KMAX
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; L=../results; export OM_END_TIME=$1 DM_KMAX=$2
g=0; for D in abacus mock; do for K in field pk; do CUDA_VISIBLE_DEVICES=$g DM_DATA=$D DM_LIK=$K nohup python cosmo3_dm_fixed.py run > $L/cosmo3-dm-${D}-${K}-k$2.out 2>&1 & g=$((g+1)); done; done; wait; date
