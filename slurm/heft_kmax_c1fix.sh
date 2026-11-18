#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.50 (user 2026-10-23): the 7.43 fine k_max scan with c_1 HELD AT 1 (literature convention): mean-subtracted
# basis (LH_HEFT_ORTHO=heft_meansub_constants_abacus.json), data normalised to mean 1 (LA_GBAR_FIX=1), LA_SCAN_C1FIX=1; otherwise
# exactly 7.43 (same samples, k_max grid, forwards, true ICs, TSC + one CIC). Original 7.43 header:
# the HEFT + FoG bias terms vs k_max on a FINE grid (21 values, 0.03-0.8; LA_SCAN_KMAX only changes
# the Gram matrices, not the forwards), at the Abacus true ICs on the production forward, whole 3x3x3 cube. TSC: LRG, satellite-
# rich, BGS_ANY-like; CIC: LRG (matched). Scan environments as 7.40 (LRG / satrich: snap_env_heft.sh, gbar 1.231) and 7.41
# (BGS_ANY-like: snap_env_3x3x3.sh, gbar 0.992). One sample per GPU.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus; RUNS=$P/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
export LA_SCAN_KMAX=0.03,0.04,0.05,0.06,0.075,0.09,0.1,0.125,0.15,0.175,0.2,0.225,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7,0.8
scan() {  # GPU tag order sample
  ( if [ "$4" = bgsany ]; then
      source $P/snap_env_3x3x3.sh
      unset LA_TRACER_SAMPLE LA_TRACER_PARAM LA_TRACER_THETA_HOLD LH_TRACER_BASIS LH_TRACER_MATTER LH_TRACER_SPLIT LH_FSAT0 \
            LH_TRACER_C0_MAT LH_HEFT_ORTHO LA_TRACER_PRIOR_SD LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
      export LH_TRACER=heft SN_A=0.8333333333333334 SN_NBAR=4.0e-3 SN_OUTP=$P/snapshot_bgsany_cluster_3x3x3 \
             LH_NBAR_MAP=$P/snapshot_bgsany_cluster_3x3x3_nbar.npy LH_DATA=$P/snapshot_bgsany_cluster_3x3x3_data.npy
    else
      source $P/snap_env_heft.sh
      [ "$4" = satrich ] && export LH_NBAR_MAP=$P/snapshot_satrich_cluster_3x3x3_nbar.npy LH_DATA=$P/snapshot_satrich_cluster_3x3x3_data.npy \
        SN_OUTP=$P/snapshot_satrich_cluster_3x3x3 SN_NBAR=3.0e-4
    fi
    unset CH_A_INI LH_HEFT_ORTHO LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
    export LH_HEFT_ORTHO=$RES/heft_meansub_constants_abacus.json LA_GBAR_FIX=1 LA_SCAN_C1FIX=1
    export CUDA_VISIBLE_DEVICES=$1 LH_NDEV=1 LH_NP=12 CH_PM_ORDER=$3
    export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 LA_DIAG_X=$RUNS/snapshot_lrg_3x3x3_eps_true.npy
    rm -rf $RUNS/lightcone_map_sharded_$2; python snapshot_halo_map.py run 128 32 $2 > $RES/heft-$2.out 2>&1 )
  echo "[c1fix] scan $2 rc $? $(date)"
}
scan 0 hbs7_lrg_tsc_c1 3 lrg &
scan 1 hbs7_sat_tsc_c1 3 satrich &
scan 2 hbs7_bgsany_tsc_c1 3 bgsany &
scan 3 hbs7_lrg_cic_c1 2 lrg &
wait
echo "[c1fix] done $(date)"
