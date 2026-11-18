#!/bin/bash
# SAMPLING_RESULTS 9.89 (user 2026-11-06, cubic terms + bin-free collapse indicator): the extra HEFT channels in the CURRENT calibrated pipeline
# (9.88: plain field likelihood, no band terms, + the cross-validated parameter calibration), 1x in-loop-PGD forward (g 0.6). Per box the plain
# leave-one-out Laplace for: base (5 channels), coll (+ coll, ncol), cub (+ d3, ds2, s3t, gst). Job host-memory cap 60 GB: noise fits 4 workers,
# Laplace 2 workers.
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
ALL="3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040 3001"
declare -A X=( [base]="" [coll]="coll,ncol" [cub]="d3,ds2,s3t,gst" ); declare -A XS=( [base]="" [coll]="127,11.6" [cub]="0.47,2.8,12,8.9" )
declare -A SS=( [base]=_heftthrpg [coll]=_hxcoll [cub]=_hxcub )
par() { NWl=$1; f=$2; shift 2; n=$#; q=$(( (n + NWl - 1) / NWl )); for w in $(seq 0 $((NWl-1))); do sub="${@:$((w*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $P; done ) & done; wait; }
env_() { source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=0.6; if [ -n "${X[$1]}" ]; then export OM_HEFT_EXTRA=${X[$1]} OM_HEFT_EXTRA_SD=${XS[$1]}; fi; }
gp() { ( env_ cub; S=${SS[cub]}; [ -f $RR/galprep_heftthr${S}_ph$1.npz ] || DM_PH=$1 DM_SET=$S python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "Error|Killed" ); }
lp1() { V=$1; b=$2; ( env_ $V; S=${SS[$V]}; f=$RR/laplace_ph${b}_heftthr_abacus_k0.3${S}30_plainloo.npz
  [ -f $f ] || DM_PH=$b DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthr${S}_n30.npz DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_plainloo \
     python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Killed" | sed "s/.*Newton step to the U minimum/$V ph$b:/" | cut -c1-120 ); }
lpbox() { for V in base coll cub; do lp1 $V $1; done; }
echo "== cub noise $(date +%T)"; par 4 gp $ALL
$PY - <<'PYEOF'
import glob, numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"
Z = [np.load(f) for f in sorted(glob.glob(R + "galprep_heftthr_hxcub_ph*.npz")) if "ph3001" not in f]; N = np.mean([z["N"] for z in Z], 0)
np.savez(R + "galnoise_heftthr_hxcub_n30.npz", k=Z[0]["k"], N=N); print("cub noise from", len(Z), "train boxes")
PYEOF
echo "== plain Laplace $(date +%T)"; par 2 lpbox $ALL; echo "== done $(date +%T)"
