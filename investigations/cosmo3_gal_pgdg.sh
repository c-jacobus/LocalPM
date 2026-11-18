#!/bin/bash
# SAMPLING_RESULTS 9.87 (user 2026-11-05: "test marginalization in calibrated likelihood"): the 9.84-9.85 calibrated potential-HEFT field likelihood
# rebuilt on the 1x IN-LOOP-PGD forward (OM_PGDL=f), calibration (noise, joint debiased band terms, leave-one-out band covariances) at g = 0.6,
# then the leave-one-out Laplace of every box at g = 0.6 / 0.3 / 0.9 with those calibration constants FIXED (g a free nuisance).
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
ALL="3001 3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040"
S=_heftthrpg; NW=4
par() { f=$1; shift; n=$#; q=$(( (n + NW - 1) / NW )); for w in $(seq 0 $((NW-1))); do sub="${@:$((w*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $P; done ) & done; wait; }
gp() { ( source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=0.6; [ -f $RR/galprep_heftthr${S}_ph$1.npz ] || DM_PH=$1 DM_SET=$S python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "galprep\]|Error" | cut -c1-160 ); }
gc() { ( source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=0.6; [ -f $RR/bandcalj_heftthr${S}30_k0.3_ph$1.npz ] || DM_PH=$1 DM_GNOISE=$RR/galnoise_heftthrpg_n30.npz DM_BANDCAL_K=0.3 DM_SET=${S}30 python cosmo3_dm_fixed.py galcal 2>&1 | grep -E "galcal\] .*k<=|Error" | cut -c1-160 ); }
lp() { ( source cosmo3_gal_env.sh heft; export OM_PGDL=f OM_PGDL_A=$G; f=$RR/laplace_ph$1_heftthr_abacus_k0.3_${S#_}30_loo30_g$G.npz; f=$RR/laplace_ph$1_heftthr_abacus_k0.3${S}30_loo30_g$G.npz
      [ -f $f ] || DM_PH=$1 DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthrpg_n30.npz DM_BANDCOV=$RR/bandcovj_heftthrpg30_k0.3_loo_$1.npz DM_BAND_DEBIAS=1 DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_loo30_g$G \
      python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error" | sed "s/.*Newton step to the U minimum/g $G ph$1:/" | cut -c1-120 ); }
echo "== galprep $(date +%T)"; par gp $ALL
$PY - <<'PYEOF'
import glob, numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"
Z = [np.load(f) for f in sorted(glob.glob(R + "galprep_heftthr_heftthrpg_ph*.npz")) if "ph3001" not in f]; N = np.mean([z["N"] for z in Z], 0)
np.savez(R + "galnoise_heftthrpg_n30.npz", k=Z[0]["k"], N=N); print("noise from", len(Z), "train boxes; N at k 0.05 / 0.2:", [round(float(N[i])) for i in (1, 7)])
PYEOF
echo "== galcal $(date +%T)"; par gc $ALL
echo "== LOO bandcov $(date +%T)"
for b in $ALL; do DM_TEST=3001,$b DM_BOUT=bandcovj_heftthrpg30_k0.3_loo_$b.npz $PY cosmo3_dm_bandcov_joint_build.py _heftthr${S}30 0.3 > /dev/null; done
for G in 0.6 0.3 0.9; do echo "== Laplace g $G $(date +%T)"; export G; par lp $ALL; done
echo "== done $(date +%T)"
