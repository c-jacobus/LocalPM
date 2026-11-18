#!/bin/bash
# 2026-10-15: validate the HEFT + FoG recalibration on the NEW dynamics (run after run_heft_recalib_newdyn.sh). At the
# Abacus TRUE ICs, production forward, held coefficients (REALISTIC_HALO_MODEL 7.25 procedure, snapshot_halo_post stoch):
#   s1  satellite-rich 3x3x1 slab, the OLD k_max = 0.2 coefficients (hbs_sat_raw)   -- the dynamics change alone
#   s2  satellite-rich 3x3x1 slab, the NEW k_max = 0.2 coefficients (hbs2_sat_raw)  -- recalibrated
#   l2  LRG 3x3x3 cube, the NEW k_max = 0.2 coefficients (hbs2_lrg_raw)
# then the T2/T3 forward gate again (T3b's matter channel fixed for HEFT). One A100, LH_NDEV=1.
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus
cd /global/u1/c/cjacobus/LocalPM/investigations
row() {  # json kmax -> "c1,..,c5 f_s sigma_1" (plain variant)
  python3 -c "
import json; d = json.load(open('$RES/heft_biasscan_$1.json'))
r = [r for r in d['variants']['plain'] if abs(r['kmax'] - $2) < 1e-9][0]
print(','.join(f'{v:.6f}' for v in r['c'][:5]), r['f_s'], r['sigma_1'])"; }
base() {  # sample(sat|lrg) "c f_s sig"
  set -- $1 $2
  if [ "$1" = sat ]; then
    source $P/snap_env.sh
    export LH_NBAR_MAP=${P}/snapshot_satrich_cluster_3x3x1_nbar.npy LH_DATA=${P}/snapshot_satrich_cluster_3x3x1_data.npy
    export SN_OUTP=${P}/snapshot_satrich_cluster_3x3x1 SN_NBAR=3.0e-4
  else
    source $P/snap_env_3x3x3.sh
  fi
  unset LA_TRACER_SAMPLE LA_TRACER_PARAM LA_TRACER_THETA_HOLD LH_TRACER_BASIS LH_TRACER_MATTER LH_TRACER_SPLIT LH_FSAT0 LH_TRACER_C0_MAT LH_HEFT_ORTHO LA_TRACER_PRIOR_SD CH_A_INI CH_PM_ORDER
  export CUDA_VISIBLE_DEVICES=0 LH_NDEV=1 LH_NP=12 LH_TRACER=heft LH_HEFT_MODE=channels
}
stoch() {  # tag sample "c f_s sig"
  ( read c fs sg <<< "$3"; base $2
    export LH_HEFT_FS=$fs LH_HEFT_SIG=$sg LH_HEFT_C0=$c LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=$c LA_GBAR_FIX=1.231 SN_GBAR=1.231 SN_CHOLD=$c
    echo "[val] $1: c $c f_s $fs sigma_1 $sg"
    SN_STOCH_KS=0.4 python snapshot_halo_post.py stoch $1 > $RES/snap-stoch-$1.out 2>&1
    echo "[val] $1 done $(date)" )
}
# VAL_ONLY=<tag>|fwd runs one step (default: all)
run_() { [ -z "${VAL_ONLY:-}" ] || [ "$VAL_ONLY" = "$1" ]; }
run_ satrich_held02_olddyn_c_newdyn && stoch satrich_held02_olddyn_c_newdyn sat "$(row hbs_sat_raw 0.2)"
run_ satrich_held02_newdyn && stoch satrich_held02_newdyn sat "$(row hbs2_sat_raw 0.2)"
run_ lrg_held02_olddyn_c_newdyn && stoch lrg_held02_olddyn_c_newdyn lrg "$(row hbs_lrg_raw 0.2)"
run_ lrg_held02_newdyn && stoch lrg_held02_newdyn lrg "$(row hbs2_lrg_raw 0.2)"
run_ fwd && ( source $P/snap_env_heft.sh; export CUDA_VISIBLE_DEVICES=0 LH_NDEV=1 LH_NP=12; unset CH_A_INI CH_PM_ORDER LH_HEFT_ORTHO
  SN_DIAG=_newdyn python snapshot_halo_tests.py fwd > $RES/snap-fwd-newdyn.out 2>&1; echo "[val] fwd done $(date)" )
