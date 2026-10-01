#!/bin/bash
# J7: recon -> L-BFGS MAP -> displace -> sample. Differs from J6 in EXACTLY the MAP step (same
# WFFULL reconstruction), so the J7-vs-J6 paired difference isolates the descent. Same truth and
# noise seeds as J5/J6, so all three arms are paired realization-for-realization.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/global/u1/c/cjacobus/LocalPM/investigations
export LOGD=$SCRATCH/hyppm_runs/heft_p3_1_logs
export FLATDIR_OUT=$LOGD
export HEFT_RES=64 HEFT_BOXSIZE=200.0 HEFT_BUDGET_FRAC=0.2
export JS_TOPUP=shell JS_FREEZE_SHELLS=2 JS_START_MODE=reconmap JS_NPILOT=8
export JS_MAP_ITERS=${J7_MAP_ITERS:-120}
unset JS_START_FILE
G=$1; shift
NS=${J7_NS:-1000}; BURN=${J7_BURN:-400}
for t in "$@"; do
  if [ -f "$LOGD/joint_summary_m${t}.json" ]; then
    echo "[gpu $G] reconmap seed $t already done, skipping"; continue
  fi
  echo "[gpu $G] starting reconmap realization $t at $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$G HEFT_TRUTH_SEED=$t JS_NOISE_SEED=$t JS_TAG=m$t \
    timeout 10800 python heft_p3_1_joint_sampler.py $NS 8 $BURN > $LOGD/j7_t$t.log 2>&1
  echo "[gpu $G] reconmap seed $t exit=$? at $(date +%H:%M:%S)"
done
echo "[gpu $G] worker done"
