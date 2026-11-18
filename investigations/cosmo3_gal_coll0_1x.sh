#!/bin/bash
# 9.89: the bin-free collapse channels WITHOUT in-loop PGD at 1x (the arm that settles 1x), as far as the node allows: noise (4 workers), then plain LOO Laplace (2 workers)
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python; S=_hxcoll0
ALL="3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"
LAP="3000 3021 3002 3022 3003 3023 3004 3025 3005 3028 3007 3029 3009 3030 3011 3031 3012 3032 3013 3033 3014 3034 3015 3035 3016 3039 3017 3040 3019 3020"
par() { NWl=$1; f=$2; shift 2; n=$#; q=$(( (n + NWl - 1) / NWl )); for w in $(seq 0 $((NWl-1))); do sub="${@:$((w*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $P; done ) & done; wait; }
env_() { source cosmo3_gal_env.sh heft; unset OM_PGDL; export OM_HEFT_EXTRA=coll,ncol OM_HEFT_EXTRA_SD=127,11.6; }
gp() { ( env_; [ -f $RR/galprep_heftthr${S}_ph$1.npz ] || DM_PH=$1 DM_SET=$S python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "Error|Killed" ); }
lp() { ( env_; [ -f $RR/laplace_ph$1_heftthr_abacus_k0.3${S}30_plainloo.npz ] || DM_PH=$1 DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthr${S}_n30.npz DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_plainloo \
  python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Killed" | sed "s/.*Newton step to the U minimum/coll0 ph$1:/" | cut -c1-120 ); }
echo "== noise $(date +%T)"; par 4 gp $ALL
$PY -c "
import glob, numpy as np; R='$RR/'; Z=[np.load(f) for f in sorted(glob.glob(R+'galprep_heftthr${S}_ph*.npz')) if 'ph3001' not in f]; N=np.mean([z['N'] for z in Z],0)
np.savez(R+'galnoise_heftthr${S}_n30.npz', k=Z[0]['k'], N=N); print('coll0 noise from', len(Z), 'train boxes')"
echo "== Laplace $(date +%T)"; par 2 lp $LAP; echo "== done $(date +%T)"
