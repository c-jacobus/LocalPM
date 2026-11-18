#!/bin/bash
# 2026-10-16: the first production-forward HEFT + FoG calibration for the BGS-like Abacus sample (z = 0.5, the 3x3x1 slab
# of SNAPSHOT_HALO_MAP.md, satellite-bearing NFW HOD), on the NEW dynamics (CIC, 2LPT at a = 0.1, 12 steps), one A100.
#   1 eps_true  the slab's true ICs as driver noise          -> hyppm_runs/snapshot_bgs_3x3x1_eps_true.npy
#   2 scan      split-mode bias scan at the true ICs          -> results/heft_biasscan_hbs2_bgs_raw.json
#   3 stoch     held k_max = 0.2 coefficients at the true ICs -> results/tracer_stoch_bgs_held02_newdyn.json
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus; RUNS=$P/hyppm_runs
cd /global/u1/c/cjacobus/LocalPM/investigations
env0() {
  source $P/snap_env_bgs.sh
  unset LA_TRACER_SAMPLE LA_TRACER_PARAM LA_TRACER_THETA_HOLD LH_TRACER_BASIS LH_TRACER_MATTER LH_TRACER_SPLIT LH_FSAT0 LH_TRACER_C0_MAT LH_HEFT_ORTHO LA_TRACER_PRIOR_SD CH_A_INI CH_PM_ORDER LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
  export SN_OUTP=$P/snapshot_bgs_cluster_3x3x1 CUDA_VISIBLE_DEVICES=0 LH_NDEV=1 LH_NP=12 LH_TRACER=heft
}
X=$RUNS/snapshot_bgs_3x3x1_eps_true.npy
[ -f $X ] || ( env0; export LH_HEFT_MODE=channels; python snapshot_halo_post.py eps_true bgs_3x3x1 > $RES/snap-epstrue-bgs.out 2>&1 ); echo "[bgs] eps_true $(date)"
( env0; export LH_HEFT_MODE=split LH_HEFT_FS=0.0 LH_HEFT_SIG=1.0 LA_DIAG=biasscan LA_SMOKE=1 LA_DIAG_X=$X
  python snapshot_halo_map.py run 128 32 hbs2_bgs_raw > $RES/heft-hbs2_bgs_raw.out 2>&1 ); echo "[bgs] scan $(date)"
read c fs sg <<< "$(python3 -c "
import json; d = json.load(open('$RES/heft_biasscan_hbs2_bgs_raw.json'))
r = [r for r in d['variants']['plain'] if abs(r['kmax'] - 0.2) < 1e-9][0]
print(','.join(f'{v:.6f}' for v in r['c'][:5]), r['f_s'], r['sigma_1'])")"
G=$(grep -o "R_obs: [0-9.]*" $RES/heft-hbs2_bgs_raw.out | head -1 | awk '{print $2}')   # the scan's own gbar
echo "[bgs] held k_max 0.2: c $c f_s $fs sigma_1 $sg gbar $G"
( env0; export LH_HEFT_MODE=channels LH_HEFT_FS=$fs LH_HEFT_SIG=$sg LH_HEFT_C0=$c LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=$c LA_GBAR_FIX=$G SN_GBAR=$G SN_CHOLD=$c
  SN_STOCH_KS=0.4 python snapshot_halo_post.py stoch bgs_held02_newdyn > $RES/snap-stoch-bgs_held02_newdyn.out 2>&1 ); echo "[bgs] stoch $(date)"
