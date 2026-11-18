#!/bin/bash
# SAMPLING_RESULTS 9.84 (user 2026-11-05): potential-boosted HEFT (9.76 threshold width) calibrated on 30 boxes like S3 / HEFT-mixture, then field and
# P(k)-only chains for all three on ph3001 and held-out ph3013, GPUs 0-2 only (GPU 3 left for another process), until the node ends.
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python; LG=../results; E=1793926535
ALL="3001 3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"
par3() { f=$1; shift; n=$#; q=$(( (n + 2) / 3 )); for g in 0 1 2; do sub="${@:$((g*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $g $P; done ) & done; wait; }
gp() { ( source cosmo3_gal_env.sh heftthr; [ -f $RR/galprep_heftthr_heftthr_ph$2.npz ] || CUDA_VISIBLE_DEVICES=$1 DM_PH=$2 python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "galprep\]|Error" ); }
echo "== A1 galprep $(date)"; par3 gp $ALL
$PY - <<'PYEOF'
import glob, numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; Z = [np.load(f) for f in sorted(glob.glob(R + "galprep_heftthr_heftthr_ph*.npz")) if "ph3001" not in f]
np.savez(R + f"galnoise_heftthr_n{len(Z)}.npz", k=Z[0]["k"], N=np.mean([z["N"] for z in Z], 0)); print("heftthr noise from", len(Z), "boxes")
PYEOF
gc() { ( source cosmo3_gal_env.sh heftthr; CUDA_VISIBLE_DEVICES=$1 DM_PH=$2 DM_GNOISE=$RR/galnoise_heftthr_n30.npz DM_BANDCAL_K=0.3 DM_SET=_heftthr30 python cosmo3_dm_fixed.py galcal 2>&1 | grep -E "galcal\] .*k<=|Error" ); ( source cosmo3_gal_env.sh heftthr; CUDA_VISIBLE_DEVICES=$1 DM_PH=$2 DM_KMAX=0.3 python cosmo3_dm_fixed.py galpk_prep 2>&1 | grep -E "galpk_prep\]|Error" ); }
echo "== A2 galcal + pk prep $(date)"; par3 gc $ALL
for T in heftthr s3 heft; do
  [ $T = heftthr ] && $PY cosmo3_dm_bandcov_joint_build.py _heftthr_heftthr30 0.3
  DM_TEST=3001,3013 DM_BOUT=bandcovj_${T}30_k0.3_loo_3013.npz $PY cosmo3_dm_bandcov_joint_build.py _${T}_${T}30 0.3 > /dev/null
  $PY cosmo3_gal_pkcov_build.py $T 0.3; DM_TEST=3001,3013 DM_PKOUT=galpkcov_${T}_k0.3_loo_3013.npz $PY cosmo3_gal_pkcov_build.py $T 0.3 > /dev/null
done
echo "== B chains $(date)"
g=0
for T in heftthr s3 heft; do
  for B in 3001 3013; do
    BC=$RR/bandcovj_${T}_${T}30_k0.3_n30.npz; PC=$RR/galpkcov_${T}_k0.3.npz; TG=; [ $B = 3013 ] && { BC=$RR/bandcovj_${T}30_k0.3_loo_3013.npz; PC=$RR/galpkcov_${T}_k0.3_loo_3013.npz; TG=loo; }
    ( source cosmo3_gal_env.sh $T; export DM_PH=$B DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_START=truth DM_PROP=0.002,0.02,0.008 OM_END_TIME=$E DM_N=20000
      CUDA_VISIBLE_DEVICES=$((g % 3)) DM_SET=_${T}30 DM_GNOISE=$RR/galnoise_${T}_n30.npz DM_BANDCOV=$BC DM_BAND_DEBIAS=1 DM_TAG=_field30$TG nohup python cosmo3_dm_fixed.py run > $LG/cosmo3-night-$T-$B-field.out 2>&1 &
      CUDA_VISIBLE_DEVICES=$(((g + 1) % 3)) DM_LIKG=pk DM_PKCOV=$PC DM_TAG=_pk30$TG nohup python cosmo3_dm_fixed.py run > $LG/cosmo3-night-$T-$B-pk.out 2>&1 & )
    g=$((g + 1))
  done
done
wait; echo "== done $(date)"
