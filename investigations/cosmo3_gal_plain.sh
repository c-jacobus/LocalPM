#!/bin/bash
# SAMPLING_RESULTS 9.86 part 1: the PLAIN (no band terms) potential-HEFT fixed-phase field likelihood: a ph3001 chain + leave-one-out Laplace on all boxes
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
( source cosmo3_gal_env.sh heft; CUDA_VISIBLE_DEVICES=0 DM_PH=3001 DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_START=truth DM_PROP=0.002,0.02,0.008 OM_END_TIME=1794001299 DM_N=20000 DM_SET=_heftthr30 DM_GNOISE=$RR/galnoise_heftthr_n30.npz DM_TAG=_plain_ph3001 nohup python cosmo3_dm_fixed.py run > ../results/cosmo3-plain-heftthr-3001.out 2>&1 & )
for b in 3001 3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040; do
  ( source cosmo3_gal_env.sh heft; CUDA_VISIBLE_DEVICES=0 DM_PH=$b DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthr_n30.npz DM_LAPLACE_ONLY=1 DM_SET=_heftthr30 DM_TAG=_plainloo python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error" | sed "s/.*U minimum/plain ph$b:/" | cut -c1-110 )
done
