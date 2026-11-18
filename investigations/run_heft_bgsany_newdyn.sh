#!/bin/bash
# 2026-10-16: HEFT + FoG calibration for a BGS_ANY-LIKE sample (REALISTIC_HALO_MODEL 7.41): ph000 z = 0.2 CompaSO haloes,
# the 'bgs' NFW-satellite HOD at n = 4e-3 (b = 1.255 vs ATLAS's BGS_ANY b_real ~ 1.27 at z = 0.2; snapshot_bgsany_catalog.py),
# whole 3x3x3 cube, snapshot at z = 0.2 (SN_A = 1/1.2), production forward on the NEW dynamics, true ICs. One A100.
#   scan   -> results/heft_biasscan_hbs2_bgsany_raw.json
#   score  held k_max = 0.2 -> results/tracer_stoch_bgsany_held02_newdyn.json (+ true-IC fields for the positivity check)
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus; RUNS=$P/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
env0() {
  source $P/snap_env_3x3x3.sh
  unset LA_TRACER_SAMPLE LA_TRACER_PARAM LA_TRACER_THETA_HOLD LH_TRACER_BASIS LH_TRACER_MATTER LH_TRACER_SPLIT LH_FSAT0 LH_TRACER_C0_MAT LH_HEFT_ORTHO LA_TRACER_PRIOR_SD CH_A_INI CH_PM_ORDER LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
  export CUDA_VISIBLE_DEVICES=0 LH_NDEV=1 LH_NP=12 LH_TRACER=heft SN_A=0.8333333333333334 SN_NBAR=4.0e-3 SN_OUTP=$P/snapshot_bgsany_cluster_3x3x3
  export LH_NBAR_MAP=$P/snapshot_bgsany_cluster_3x3x3_nbar.npy LH_DATA=$P/snapshot_bgsany_cluster_3x3x3_data.npy
}
T=hbs2_bgsany_raw
[ -f $RES/heft_biasscan_$T.json ] || ( env0; export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 LA_DIAG_X=$RUNS/snapshot_lrg_3x3x3_eps_true.npy
  rm -rf $RUNS/lightcone_map_sharded_$T; python snapshot_halo_map.py run 128 32 $T > $RES/heft-$T.out 2>&1 ); echo "[ba] scan $(date)"
read c fs sg <<< "$(python3 -c "
import json; d = json.load(open('$RES/heft_biasscan_$T.json'))
r = [r for r in d['variants']['plain'] if abs(r['kmax'] - 0.2) < 1e-9][0]
print(','.join(f'{v:.6f}' for v in r['c'][:5]), r['f_s'], r['sigma_1'])")"
G=$(grep -o "R_obs: [0-9.]*" $RES/heft-$T.out | head -1 | awk '{print $2}')
echo "[ba] held k_max 0.2: c $c f_s $fs sigma_1 $sg gbar $G"
( env0; export LH_HEFT_MODE=channels LH_HEFT_FS=$fs LH_HEFT_SIG=$sg LH_HEFT_C0=$c LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=$c LA_GBAR_FIX=$G SN_GBAR=$G SN_CHOLD=$c
  SN_STOCH_KS=0.4 python snapshot_halo_post.py stoch bgsany_held02_newdyn > $RES/snap-stoch-bgsany_held02_newdyn.out 2>&1 ); echo "[ba] stoch $(date)"
