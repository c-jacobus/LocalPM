#!/bin/bash
# Run a list of J5 realizations sequentially on ONE GPU. Usage: j5_worker.sh <gpu> <seed>...
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/global/u1/c/cjacobus/LocalPM/investigations
export LOGD=$SCRATCH/hyppm_runs/heft_p3_1_logs FLATDIR_OUT=$LOGD
export HEFT_RES=64 HEFT_BOXSIZE=200.0 HEFT_BUDGET_FRAC=0.2
export JS_TOPUP=shell JS_FREEZE_SHELLS=2
# The pilot is now only a starting guess -- burn-in adaptation sets the real step size -- so spend
# fewer samples on it. The confirmation re-measure is kept: it costs little and it caught a real
# fluke in flight.
export JS_NPILOT=8
unset JS_START_FILE   # each realization starts at ITS OWN truth field, displaced
G=$1; shift
NS=${J5_NS:-1000}; BURN=${J5_BURN:-400}
for t in "$@"; do
  if [ -f "$LOGD/joint_summary_t${t}_s${t}.json" ]; then
    echo "[gpu $G] seed $t already done, skipping"; continue
  fi
  echo "[gpu $G] starting truth/noise seed $t at $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$G HEFT_TRUTH_SEED=$t JS_NOISE_SEED=$t \
    timeout 7200 python heft_p3_1_joint_sampler.py $NS 8 $BURN > $LOGD/j5_t$t.log 2>&1
  echo "[gpu $G] seed $t exit=$? at $(date +%H:%M:%S)"
done
echo "[gpu $G] worker done"
