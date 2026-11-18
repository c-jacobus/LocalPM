#!/bin/bash
# 9.87 follow-on: g = 0.3 / 0.9 for every box as U + gradient at the truth with the box's g = 0.6 Hessian (DM_H_FROM), as soon as that exists.
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; S=_heftthrpg; NW=4
ALL="3001 3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"
lg() { for G in 0.3 0.9; do ( source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=$G; h=$RR/laplace_ph$1_heftthr_abacus_k0.3${S}30_loo30_g0.6.npz; f=$RR/laplace_ph$1_heftthr_abacus_k0.3${S}30_loo30_g$G.npz
      until [ -f $h ]; do sleep 30; done
      [ -f $f ] || DM_H_FROM=$h DM_PH=$1 DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthrpg_n30.npz DM_BANDCOV=$RR/bandcovj_heftthrpg30_k0.3_loo_$1.npz DM_BAND_DEBIAS=1 DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_loo30_g$G \
      python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error" | sed "s/.*Newton step to the U minimum/g $G ph$1:/" | cut -c1-120 ); done; }
n=31; q=$(( (n + NW - 1) / NW )); set -- $ALL
for w in $(seq 0 $((NW-1))); do sub="${@:$((w*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do lg $P; done ) & done; wait; echo "== done $(date +%T)"
