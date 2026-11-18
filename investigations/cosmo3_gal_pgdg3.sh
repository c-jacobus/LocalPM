#!/bin/bash
# 9.87 restart under the job's 56 GiB host-memory limit (each Laplace process peaks 15-21 GiB): TWO workers. Per box: the full leave-one-out
# Laplace at g = 0.6, then U + gradient at g = 0.3 and 0.9 with that box's g = 0.6 Hessian (DM_H_FROM).
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; S=_heftthrpg; NW=2
ALL="3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040 3001"
one() { b=$1; G=$2; HF=$3; ( source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=$G; f=$RR/laplace_ph${b}_heftthr_abacus_k0.3${S}30_loo30_g$G.npz
  [ -f $f ] || env ${HF:+DM_H_FROM=$HF} DM_PH=$b DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthrpg_n30.npz DM_BANDCOV=$RR/bandcovj_heftthrpg30_k0.3_loo_$b.npz DM_BAND_DEBIAS=1 \
     DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_loo30_g$G python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Killed" | sed "s/.*Newton step to the U minimum/g $G ph$b:/" | cut -c1-120 ); }
box() { h=$RR/laplace_ph$1_heftthr_abacus_k0.3${S}30_loo30_g0.6.npz; one $1 0.6 ""; [ -f $h ] && { one $1 0.3 $h; one $1 0.9 $h; }; }
set -- $ALL; n=$#; q=$(( (n + NW - 1) / NW ))
for w in $(seq 0 $((NW-1))); do sub="${@:$((w*q+1)):$q}"; ( for P in $sub; do box $P; done ) & done; wait; echo "== done $(date +%T)"
