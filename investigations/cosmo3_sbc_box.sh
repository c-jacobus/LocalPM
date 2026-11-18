#!/bin/bash
# SAMPLING_RESULTS 9.86: one SBC chain; args: GPU BOX END_EPOCH
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_sbc_env.sh
CUDA_VISIBLE_DEVICES=$1 OM_DATA_FILE=$R/cosmo3_dm/sbc_data_ph$2.npz OM_TAG=sbc_heftthr_ph$2 OM_CHAIN=0 OM_END_TIME=$3 exec python cosmo3.py run >> ../results/cosmo3-sbc-heftthr-ph$2.out 2>&1
