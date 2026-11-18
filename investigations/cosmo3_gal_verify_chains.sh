#!/bin/bash
# SAMPLING_RESULTS 9.85: verification chains -- potential-HEFT field level (debiased band terms, leave-one-out calibration) on three more held-out
# boxes, GPUs 1-3 (GPU 0 belongs to another process), after the leave-one-out Laplace set is done
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
until [ $(ps -eo args | grep -c "[c]osmo3_gal_loo_all.sh") -eq 0 ]; do sleep 60; done
g=1; for B in 3005 3020 3031; do
  ( source cosmo3_gal_env.sh heft; export DM_PH=$B DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_START=truth DM_PROP=0.002,0.02,0.008 OM_END_TIME=1793948661 DM_N=20000 DM_SET=_heftthr30 \
      DM_GNOISE=$RR/galnoise_heftthr_n30.npz DM_BANDCOV=$RR/bandcovj_heftthr30_k0.3_loo_$B.npz DM_BAND_DEBIAS=1 DM_TAG=_field30loo_ph$B
    CUDA_VISIBLE_DEVICES=$g nohup python cosmo3_dm_fixed.py run > ../results/cosmo3-verify-heftthr-$B.out 2>&1 & )
  g=$((g + 1)); done; wait
