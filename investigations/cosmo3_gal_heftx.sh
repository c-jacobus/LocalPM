#!/bin/bash
# SAMPLING_RESULTS 9.88 (user 2026-11-06: "try the calibration of the cubic terms and test locally. Also try a bin-free collapse indicator"):
# the 9.84-9.87 calibrated potential-HEFT field likelihood on the 1x in-loop-PGD forward (g 0.6, as 9.87's "g held" row), with extra HEFT
# channels (OM_HEFT_EXTRA), full pipeline per variant: noise (30 train boxes), joint band calibration (31), leave-one-out band covariances,
# leave-one-out Laplace (31). Priors on the extras N(0, (5 / rms)^2) from heft_extra_gate.py's absolute operator statistics.
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python; NW=4
ALL="3001 3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"
declare -A X=( [coll]="coll,ncol" [cub]="d3,ds2,s3t,gst" [all]="d3,ds2,s3t,gst,coll,ncol" )
declare -A XS=( [coll]="127,11.6" [cub]="0.47,2.8,12,8.9" [all]="0.47,2.8,12,8.9,127,11.6" )
# 2026-11-06: this job's host-memory cap is 60 GB (memory.max; 20 OOM kills with 4 Laplace workers): galprep / galcal 4 workers (~8 GB each),
# Laplace 2 workers (15-21 GB each). HX_LAP_BOXES limits the Laplace boxes (time budget).
par() { f=$1; shift; n=$#; q=$(( (n + NW - 1) / NW )); for w in $(seq 0 $((NW-1))); do sub="${@:$((w*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $P; done ) & done; wait; }
parl() { NW0=$NW; NW=2; par "$@"; NW=$NW0; }
env_() { source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=0.6 OM_HEFT_EXTRA=${X[$V]} OM_HEFT_EXTRA_SD=${XS[$V]}; }
gp() { ( env_; [ -f $RR/galprep_heftthr${S}_ph$1.npz ] || DM_PH=$1 DM_SET=$S python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "galprep\]|Error|Killed" | cut -c1-170 ); }
gc() { ( env_; [ -f $RR/bandcalj_heftthr${S}30_k0.3_ph$1.npz ] || DM_PH=$1 DM_GNOISE=$RR/galnoise_heftthr${S}_n30.npz DM_BANDCAL_K=0.3 DM_SET=${S}30 python cosmo3_dm_fixed.py galcal 2>&1 | grep -E "Error|Killed" | cut -c1-170 ); }
lp() { ( env_; f=$RR/laplace_ph$1_heftthr_abacus_k0.3${S}30_loo30.npz
  [ -f $f ] || DM_PH=$1 DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthr${S}_n30.npz DM_BANDCOV=$RR/bandcovj_heftthr${S}30_k0.3_loo_$1.npz DM_BAND_DEBIAS=1 \
     DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_loo30 python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Killed" | sed "s/.*Newton step to the U minimum/$V ph$1:/" | cut -c1-120 ); }
for V in "$@"; do
  export V S=_hx$V
  echo "== $V (${X[$V]}) galprep $(date +%T)"; par gp $ALL
  $PY - "$S" <<'PYEOF'
import glob, sys, numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; S = sys.argv[1]
Z = [np.load(f) for f in sorted(glob.glob(R + f"galprep_heftthr{S}_ph*.npz")) if "ph3001" not in f]; N = np.mean([z["N"] for z in Z], 0)
np.savez(R + f"galnoise_heftthr{S}_n30.npz", k=Z[0]["k"], N=N); print("noise from", len(Z), "train boxes; N at k 0.05 / 0.2:", [round(float(N[i])) for i in (1, 7)])
PYEOF
  echo "== $V galcal $(date +%T)"; par gc $ALL
  for b in $ALL; do DM_TEST=3001,$b DM_BOUT=bandcovj_heftthr${S}30_k0.3_loo_$b.npz $PY cosmo3_dm_bandcov_joint_build.py _heftthr${S}30 0.3 > /dev/null; done
  echo "== $V Laplace $(date +%T)"; parl lp ${HX_LAP_BOXES:-$ALL}
  echo "== $V done $(date +%T)"
done
