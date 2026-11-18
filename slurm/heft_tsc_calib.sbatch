#!/bin/bash
#SBATCH --job-name=hyppm-heft-tsc
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/heft-tsc-calib-%j.out
# REALISTIC_HALO_MODEL.md 7.42 / SAMPLING_RESULTS.md 9.13: HEFT + FoG calibration on the production forward with a TSC N-body
# (CH_PM_ORDER=3; the painting is already TSC). The 7.40 / 7.41 recipe (biasscan at the Abacus true ICs, k_max 0.2 row held,
# snapshot_halo_post stoch scoring), whole 3x3x3 cube, new tags (run dirs pinned to TSC). Four GPU queues:
#   Q0  forward gate (T2 / T3a / T3b) on TSC; then the CIC k_max-0.2 coefficients scored on TSC (lrg, satrich, bgsany) and the
#       satrich cube baseline on CIC (the 7.40 satrich held score was on the slab)
#   Q1  LRG scan on TSC -> held score;  Q2 satrich scan on TSC -> held score;  Q3 BGS_ANY-like scan on TSC -> held score
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus; RUNS=$P/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
env0() {  # GPU sample(lrg|satrich|bgsany) order(2|3)
  source $P/snap_env_3x3x3.sh
  unset LA_TRACER_SAMPLE LA_TRACER_PARAM LA_TRACER_THETA_HOLD LH_TRACER_BASIS LH_TRACER_MATTER LH_TRACER_SPLIT LH_FSAT0 \
        LH_TRACER_C0_MAT LH_HEFT_ORTHO LA_TRACER_PRIOR_SD CH_A_INI LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE LA_TRACER_FIXED \
        LH_HEFT_C0 SN_CHOLD LA_FREEZE LA_KPIN_CAP
  export CUDA_VISIBLE_DEVICES=$1 LH_NDEV=1 LH_NP=12 LH_TRACER=heft CH_PM_ORDER=$3
  case $2 in
    lrg) export LH_DATA=$P/snapshot_lrg_cluster_3x3x3_data.npy LH_NBAR_MAP=$P/snapshot_lrg_cluster_3x3x3_nbar.npy SN_OUTP=$P/snapshot_lrg_cluster_3x3x3;;
    satrich) export LH_DATA=$P/snapshot_satrich_cluster_3x3x3_data.npy LH_NBAR_MAP=$P/snapshot_satrich_cluster_3x3x3_nbar.npy \
               SN_OUTP=$P/snapshot_satrich_cluster_3x3x3 SN_NBAR=3.0e-4;;
    bgsany) export LH_DATA=$P/snapshot_bgsany_cluster_3x3x3_data.npy LH_NBAR_MAP=$P/snapshot_bgsany_cluster_3x3x3_nbar.npy \
              SN_OUTP=$P/snapshot_bgsany_cluster_3x3x3 SN_NBAR=4.0e-3 SN_A=0.8333333333333334;;
  esac
}
row() {  # scan tag -> "c f_s sigma_1 gbar" at k_max 0.2 (plain variant; gbar from the scan log)
  python3 -c "
import json; d = json.load(open('$RES/heft_biasscan_$1.json'))
r = [r for r in d['variants']['plain'] if abs(r['kmax'] - 0.2) < 1e-9][0]
print(','.join(f'{v:.6f}' for v in r['c'][:5]), r['f_s'], r['sigma_1'])" | tr '\n' ' '
  grep -o "R_obs: [0-9.]*" $RES/heft-$1.out | head -1 | awk '{print $2}'; }
scan() {  # GPU sample tag
  ( env0 $1 $2 3; export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 \
      LA_DIAG_X=$RUNS/snapshot_lrg_3x3x3_eps_true.npy
    rm -rf $RUNS/lightcone_map_sharded_$3; python snapshot_halo_map.py run 128 32 $3 > $RES/heft-$3.out 2>&1 )
  echo "[tsc] scan $3 rc $? $(date)"
}
score() {  # GPU sample order coef-scan-tag out-tag
  read c fs sg G <<< "$(row $4)"
  ( env0 $1 $2 $3; export LH_HEFT_MODE=channels LH_HEFT_FS=$fs LH_HEFT_SIG=$sg LH_HEFT_C0=$c LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=$c \
      LA_GBAR_FIX=$G SN_GBAR=$G SN_CHOLD=$c
    SN_STOCH_KS=0.4 python snapshot_halo_post.py stoch $5 > $RES/snap-stoch-$5.out 2>&1 )
  echo "[tsc] score $5 (order $3, coefficients of $4: c $c f_s $fs sigma_1 $sg gbar $G) rc $? $(date)"
}
( ( env0 0 lrg 3; export LH_TRACER=heft; SN_DIAG=_tsc python snapshot_halo_tests.py fwd > $RES/snap-fwd-tsc.out 2>&1 ); echo "[tsc] fwd $(date)"
  score 0 lrg 3 hbs2_lrg_raw lrg_held02_ciccoef_tsc
  score 0 satrich 3 hbs2_sat_raw satrich_held02_ciccoef_tsc
  score 0 satrich 2 hbs2_sat_raw satrich_held02_cube_cic
  score 0 bgsany 3 hbs2_bgsany_raw bgsany_held02_ciccoef_tsc ) &
( scan 1 lrg hbs3_lrg_tsc; score 1 lrg 3 hbs3_lrg_tsc lrg_held02_tsc ) &
( scan 2 satrich hbs3_sat_tsc; score 2 satrich 3 hbs3_sat_tsc satrich_held02_tsc ) &
( scan 3 bgsany hbs3_bgsany_tsc; score 3 bgsany 3 hbs3_bgsany_tsc bgsany_held02_tsc ) &
wait
echo "[tsc] all done $(date)"
