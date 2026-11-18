#!/bin/bash
# SAMPLING_RESULTS 9.80: joint band calibration on boxes at one resolution; args: RES(mf2|mf1) GPU boxes...
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz
if [ "$1" = mf2 ]; then export OM_MF=2 DM_SET=_cbmf2 DM_BCSUF=; TL=tfield_loo_; T18=tfield_c000_mf2_n18.npz; else export OM_MF=1 DM_SET=_cb DM_BCSUF=_mf1; TL=tfield_mf1_loo_; T18=tfield_c000_mf1_n18.npz; fi
G=$2; shift 2
for P in "$@"; do TF=$RR/$TL$P.npz; [ "$P" = 3001 ] && TF=$RR/$T18; CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_TFIELD=$TF python cosmo3_dm_fixed.py bandcal 2>&1 | grep -E "JOINT|Error|Trace"; done
