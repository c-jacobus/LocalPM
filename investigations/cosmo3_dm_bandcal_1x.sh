#!/bin/bash
# SAMPLING_RESULTS 9.79: per-band shifts at 1x (MF 1, SET _cb), leave-one-out T (tfield_mf1_loo_*), -> bandcal_mf1_ph*.npz; args GPU, boxes
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz OM_MF=1 DM_SET=_cb DM_BCSUF=_mf1
G=$1; shift
for P in "$@"; do TF=$RR/tfield_mf1_loo_$P.npz; [ "$P" = 3001 ] && TF=$RR/tfield_c000_mf1_n18.npz; CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_TFIELD=$TF python cosmo3_dm_fixed.py bandcal 2>&1 | grep -E "\->|Error|Trace"; done
