#!/bin/bash
# SAMPLING_RESULTS 9.78: the field-level (fieldT, T + marginalised T error) Newton shift from the truth on each train box, its T calibrated
# leave-one-out (tfield_loo_<box>.npz), at DM_KMAX; args: GPU, boxes...
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_dm_env.sh; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
export C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz OM_MF=2 DM_SET=_cbmf2 DM_LIK=fieldT DM_DATA=abacus DM_LAPLACE_ONLY=1 DM_KMAX=${DM_KMAX:-0.3}
G=$1; shift
for P in "$@"; do CUDA_VISIBLE_DEVICES=$G DM_PH=$P DM_TFIELD=$RR/tfield_loo_$P.npz DM_TAG=_lapbox python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Trace"; done
