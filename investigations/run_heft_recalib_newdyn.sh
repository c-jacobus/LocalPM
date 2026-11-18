#!/bin/bash
# 2026-10-15: validate + recalibrate HEFT + FoG on the NEW production dynamics (CIC, 2LPT at a = 0.1, 12 BullFrog steps;
# GRAVITY_SPLIT_RESULTS "Late 2LPT start"). Same cube, data, true ICs and driver scan as REALISTIC_HALO_MODEL 7.23-7.24
# (/pscratch/sd/c/cjacobus/heft_scans_v2.sh), but one A100 (LH_NDEV=1, the 27 chunks in sequence) and NEW tags, so the
# run directories are stamped with the new dynamics (the hbs_* ones are legacy TSC / 0.01 / 16).
#   1  fwd   T2 / T3a / T3b on the new dynamics (results/gate_snapshot_T2T3_forward_newdyn.json): is the T3a deficit gone?
#   2  scan  LRG raw basis, satellite-rich raw basis (results/heft_biasscan_hbs2_{lrg,sat}_raw.json)
RES=/global/u1/c/cjacobus/LocalPM/results; RUNS=/pscratch/sd/c/cjacobus/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
source /pscratch/sd/c/cjacobus/snap_env_heft.sh
export CUDA_VISIBLE_DEVICES=0 LH_NDEV=1 LH_NP=12
unset CH_A_INI CH_PM_ORDER LH_HEFT_ORTHO
[ "${SKIP_FWD:-0}" = 1 ] || { SN_DIAG=_newdyn python snapshot_halo_tests.py fwd > $RES/snap-fwd-newdyn.out 2>&1; echo "[chain] fwd done $(date)"; }
export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 \
       LA_DIAG_X=$RUNS/snapshot_lrg_3x3x3_eps_true.npy
unset LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
python snapshot_halo_map.py run 128 32 hbs2_lrg_raw > $RES/heft-hbs2_lrg_raw.out 2>&1; echo "[chain] lrg scan done $(date)"
export LH_NBAR_MAP=/pscratch/sd/c/cjacobus/snapshot_satrich_cluster_3x3x3_nbar.npy \
       LH_DATA=/pscratch/sd/c/cjacobus/snapshot_satrich_cluster_3x3x3_data.npy \
       SN_OUTP=/pscratch/sd/c/cjacobus/snapshot_satrich_cluster_3x3x3 SN_NBAR=3.0e-4
python snapshot_halo_map.py run 128 32 hbs2_sat_raw > $RES/heft-hbs2_sat_raw.out 2>&1; echo "[chain] sat scan done $(date)"
