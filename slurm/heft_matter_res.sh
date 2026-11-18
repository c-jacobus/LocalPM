#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.46: the true-IC forward at 1x (FFT-IC control) and 2x resolution, TSC N-body, r(k) vs Abacus.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
RES=/global/u1/c/cjacobus/LocalPM/results; P=/pscratch/sd/c/cjacobus
cd /global/u1/c/cjacobus/LocalPM/investigations
run() {  # GPU F LABEL
  ( source $P/snap_env_heft.sh
    unset CH_A_INI LH_HEFT_ORTHO LA_TRACER_C_HOLD LA_STOCH_MAP LA_STOCH_NOISE
    export LH_LR=global CUDA_VISIBLE_DEVICES=$1 LH_NDEV=1 LH_NP=12 CH_PM_ORDER=3 HX_F=$2 HX_TAG=lrg_held02_tsc LH_HEFT_MODE=channels
    python heft_matter_res.py $3 > $RES/heft-matter-res-$3.out 2>&1 )
  echo "[res] $3 rc $? $(date)"
}
run 0 1 tsc_f1_fftic &
run 1 2 tsc_f2_fftic &
wait
