#!/bin/bash
# SAMPLING_RESULTS 9.79: the 1x (MF 1) calibration: preps (SET _cb), then per-box band shifts with leave-one-out T (bandcal_mf1_*); args: GPU, boxes
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz OM_MF=1 DM_SET=_cb
G=$1; shift
for P in "$@"; do [ -f $RR/data_ph${P}_cb.npz ] || CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_S_FILE=$RR/s_ph${P}_cb.npz python cosmo3_dm_fixed.py prep 2>&1 | grep -E "prep\] ->|Error|Trace"; done
