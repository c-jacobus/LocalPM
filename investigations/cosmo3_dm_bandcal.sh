#!/bin/bash
# SAMPLING_RESULTS 9.79: per-band parameter shifts on boxes (args: GPU, boxes...); train boxes use their leave-one-out T, 3001 the 18-box T
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz OM_MF=2 DM_SET=_cbmf2
G=$1; shift
for P in "$@"; do TF=$RR/tfield_loo_$P.npz; [ "$P" = 3001 ] && TF=$RR/tfield_c000_mf2_n18.npz; CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_TFIELD=$TF python cosmo3_dm_fixed.py bandcal 2>&1 | grep -E "bandcal\]|Error|Trace"; done
