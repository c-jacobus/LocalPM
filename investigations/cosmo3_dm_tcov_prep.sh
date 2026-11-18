#!/bin/bash
# SAMPLING_RESULTS 9.75: per-box Abacus / forward (MF 2, cb normalisation) for the covariance of ln T over c000 small boxes; one GPU per arg list
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz OM_MF=2; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
G=$1; shift
for P in "$@"; do
  [ -f $RR/data_ph${P}_cbmf2.npz ] && continue
  CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_SET=_cb python cosmo3_dm_fixed.py phases && CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_SET=_cbmf2 DM_S_FILE=$RR/s_ph${P}_cb.npz python cosmo3_dm_fixed.py prep
done
