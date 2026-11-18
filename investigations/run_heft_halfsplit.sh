#!/bin/bash
# 2026-10-16: OUT-OF-SAMPLE check of the production-forward HEFT + FoG calibration (REALISTIC_HALO_MODEL 7.40 was oracle:
# fit and scored on the same data). The 3x3x3 cube footprint [64, 320)^3 split across the LOS (driver axis 0) into
# hA = [64, 192) and hB = [192, 320) (250 x 500 x 500 Mpc/h each; half-footprint nbar maps
# /pscratch/sd/c/cjacobus/snapshot_<s>_cluster_3x3x3_h{A,B}_nbar.npy, data / meta symlinked). Per sample:
#   scan  biasscan at the true ICs on each half           -> results/heft_biasscan_hbs2_<s>_h{A,B}.json
#   score each half's k_max = 0.2 fit on BOTH halves (held) -> results/tracer_stoch_<s>_fit{A,B}_on{A,B}.json
# cross (fitA_onB, fitB_onA) = out of sample; own (fitA_onA, fitB_onB) = in sample. One A100, new dynamics.
#   HS_SAMPLES="lrg satrich" (default), HS_STEP=scan|score|all
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus; RUNS=$P/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
env0() {  # sample
  source $P/snap_env_3x3x3.sh
  unset LA_TRACER_SAMPLE LA_TRACER_PARAM LA_TRACER_THETA_HOLD LH_TRACER_BASIS LH_TRACER_MATTER LH_TRACER_SPLIT LH_FSAT0 LH_TRACER_C0_MAT LH_HEFT_ORTHO LA_TRACER_PRIOR_SD CH_A_INI CH_PM_ORDER LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
  export CUDA_VISIBLE_DEVICES=0 LH_NDEV=1 LH_NP=12 LH_TRACER=heft LH_DATA=$P/snapshot_$1_cluster_3x3x3_data.npy
  [ "$1" = satrich ] && export SN_NBAR=3.0e-4
}
row() {  # tag -> "c f_s sigma_1 gbar" at k_max 0.2 (plain variant; gbar from the scan log)
  python3 -c "
import json; d = json.load(open('$RES/heft_biasscan_$1.json'))
r = [r for r in d['variants']['plain'] if abs(r['kmax'] - 0.2) < 1e-9][0]
print(','.join(f'{v:.6f}' for v in r['c'][:5]), r['f_s'], r['sigma_1'])" | tr '\n' ' '
  grep -o "R_obs: [0-9.]*" $RES/heft-$1.out | head -1 | awk '{print $2}'; }
for s in ${HS_SAMPLES:-lrg satrich}; do
  if [ "${HS_STEP:-all}" != score ]; then
    for h in A B; do
      [ -f $RES/heft_biasscan_hbs2_${s}_h$h.json ] && continue
      ( env0 $s; export LH_NBAR_MAP=$P/snapshot_${s}_cluster_3x3x3_h${h}_nbar.npy SN_OUTP=$P/snapshot_${s}_cluster_3x3x3_h$h
        export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 LA_DIAG_X=$RUNS/snapshot_lrg_3x3x3_eps_true.npy
        rm -rf $RUNS/lightcone_map_sharded_hbs2_${s}_h$h
        python snapshot_halo_map.py run 128 32 hbs2_${s}_h$h > $RES/heft-hbs2_${s}_h$h.out 2>&1 )
      echo "[hs] scan $s h$h $(date)"
    done
  fi
  [ "${HS_STEP:-all}" = scan ] && continue
  for f in A B; do
    read c fs sg G <<< "$(row hbs2_${s}_h$f)"
    for o in A B; do
      t=${s}_fit${f}_on$o
      ( env0 $s; export SN_OUTP=$P/snapshot_${s}_cluster_3x3x3_h$o LH_NBAR_MAP=$P/snapshot_${s}_cluster_3x3x3_h${o}_nbar.npy
        export LH_HEFT_MODE=channels LH_HEFT_FS=$fs LH_HEFT_SIG=$sg LH_HEFT_C0=$c LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=$c LA_GBAR_FIX=$G SN_GBAR=$G SN_CHOLD=$c
        SN_STOCH_KS=0.4 python snapshot_halo_post.py stoch $t > $RES/snap-stoch-$t.out 2>&1 )
      echo "[hs] score $t (c $c f_s $fs sigma_1 $sg gbar $G) $(date)"
    done
  done
done
echo "[hs] done $(date)"
