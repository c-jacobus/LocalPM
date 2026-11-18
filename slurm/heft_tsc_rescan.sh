#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.42: the LRG / satellite-rich TSC bias scans in the EXACT 7.40 scan environment (snap_env_heft.sh:
# held starting coefficients, gbar 1.231 -- the coefficients scale with gbar, so CIC and TSC must share it), then the held
# k_max-0.2 scores (same scoring env as heft_tsc_calib.sbatch). GPU 1 = LRG, GPU 2 = satrich.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus; RUNS=$P/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
eval "$(sed -n '/^env0() {/,/^}/p;/^row() {/,/^  grep -o/p;/^score() {/,/^}/p' /global/u1/c/cjacobus/LocalPM/slurm/heft_tsc_calib.sbatch)"
row() { python3 -c "
import json; d = json.load(open('$RES/heft_biasscan_$1.json'))
r = [r for r in d['variants']['plain'] if abs(r['kmax'] - 0.2) < 1e-9][0]
print(','.join(f'{v:.6f}' for v in r['c'][:5]), r['f_s'], r['sigma_1'])" | tr '\n' ' '
  grep -o "R_obs: [0-9.]*" $RES/heft-$1.out | head -1 | awk '{print $2}'; }
scan7() {  # GPU tag [satrich]
  ( source $P/snap_env_heft.sh
    unset CH_A_INI LH_HEFT_ORTHO
    export CUDA_VISIBLE_DEVICES=$1 LH_NDEV=1 LH_NP=12 CH_PM_ORDER=3
    [ "${3:-}" = satrich ] && export LH_NBAR_MAP=$P/snapshot_satrich_cluster_3x3x3_nbar.npy LH_DATA=$P/snapshot_satrich_cluster_3x3x3_data.npy \
      SN_OUTP=$P/snapshot_satrich_cluster_3x3x3 SN_NBAR=3.0e-4
    export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 LA_DIAG_X=$RUNS/snapshot_lrg_3x3x3_eps_true.npy
    unset LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
    rm -rf $RUNS/lightcone_map_sharded_$2; python snapshot_halo_map.py run 128 32 $2 > $RES/heft-$2.out 2>&1 )
  echo "[rescan] scan $2 rc $? $(date)"
}
( scan7 1 hbs3_lrg_tsc; score 1 lrg 3 hbs3_lrg_tsc lrg_held02_tsc ) &
( scan7 2 hbs3_sat_tsc satrich; score 2 satrich 3 hbs3_sat_tsc satrich_held02_tsc ) &
wait
echo "[rescan] done $(date)"
