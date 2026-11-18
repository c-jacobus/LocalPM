#!/bin/bash
# SAMPLING_RESULTS 9.82: the galaxy calibration on all 31 HOD boxes (30 train + ph3001), and a leave-one-out Laplace over every box.
cd /global/u1/c/cjacobus/LocalPM/investigations; L=../results; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
ALL="3001 3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"
NEW="3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"; NEWG="3015 3016 3017 3019 3020 3021 3022 $NEW"
par4() { # run "$1" (a function name) over the remaining args split across 4 GPUs
  f=$1; shift; set -- "$@"; n=$#; q=$(( (n + 3) / 4 )); for g in 0 1 2 3; do sub="${@:$((g*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $g $P; done ) & done; wait; }
ph() { ( source cosmo3_dm_env.sh; [ -f $RR/s_ph$2_cb.npz ] || CUDA_VISIBLE_DEVICES=$1 C3_CAMB=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz DM_SET=_cb DM_PH=$2 python cosmo3_dm_fixed.py phases 2>&1 | grep -E "phases\] ->|Error" ); }
gp() { for T in s3 heft; do ( source cosmo3_gal_env.sh $T; [ -f $RR/galprep_${T}_${T}_ph$2.npz ] || CUDA_VISIBLE_DEVICES=$1 DM_PH=$2 python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "galprep\]|Error" ); done; }
echo "== stage 1 phases $(date)"; par4 ph $NEW
echo "== stage 2 galprep $(date)"; par4 gp $NEWG
echo "== stage 3 noise $(date)"; $PY - <<'PYEOF'
import glob, numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"
for T in ("heft", "s3"):
    Z = [np.load(f) for f in sorted(glob.glob(R + f"galprep_{T}_{T}_ph*.npz")) if "ph3001" not in f]; N = np.mean([z["N"] for z in Z], 0)
    np.savez(R + f"galnoise_{T}_n{len(Z)}.npz", k=Z[0]["k"], N=N); print(T, len(Z), "train boxes; N at k 0.05/0.2:", [round(float(N[i])) for i in (1, 7)])
PYEOF
gc() { for T in s3 heft; do ( source cosmo3_gal_env.sh $T; CUDA_VISIBLE_DEVICES=$1 DM_PH=$2 DM_GNOISE=$RR/galnoise_${T}_n30.npz DM_BANDCAL_K=0.3 DM_SET=_${T}30 python cosmo3_dm_fixed.py galcal 2>&1 | grep -E "galcal\] .*k<=|Error" ); done; }
echo "== stage 4 galcal $(date)"; par4 gc $ALL
echo "== stage 5 LOO bandcov $(date)"
for T in s3 heft; do for b in $ALL; do DM_TEST=3001,$b DM_BOUT=bandcovj_${T}30_k0.3_loo_$b.npz $PY cosmo3_dm_bandcov_joint_build.py _${T}_${T}30 0.3 > /dev/null; done; $PY cosmo3_dm_bandcov_joint_build.py _${T}_${T}30 0.3; done
lp() { for T in s3 heft; do ( source cosmo3_gal_env.sh $T; CUDA_VISIBLE_DEVICES=$1 DM_PH=$2 DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_${T}_n30.npz DM_BANDCOV=$RR/bandcovj_${T}30_k0.3_loo_$2.npz DM_BAND_DEBIAS=1 DM_LAPLACE_ONLY=1 DM_SET=_${T}30 DM_TAG=_loo30 python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error" | sed "s/.*U minimum/LOO $T ph$2:/" | cut -c1-110 ); done; }
echo "== stage 6 LOO Laplace $(date)"; par4 lp $ALL
echo "== done $(date)"
