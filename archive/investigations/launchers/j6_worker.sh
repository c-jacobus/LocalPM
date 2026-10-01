#!/bin/bash
# J6: same realizations as J5 (same truth AND noise seeds) but started from the RECONSTRUCTION
# alone -- no MAP descent, no access to the truth. Pairing the seeds with J5 is the point: J5's
# truth-field start is the best case, J6's recon start is what is actually deployable, and the
# paired difference isolates the basin-selection step from realization scatter.
# JS_TAG keeps J6's outputs from overwriting J5's, since the seeds are deliberately identical.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/global/u1/c/cjacobus/LocalPM/investigations
export LOGD=$SCRATCH/hyppm_runs/heft_p3_1_logs FLATDIR_OUT=$LOGD
export HEFT_RES=64 HEFT_BOXSIZE=200.0 HEFT_BUDGET_FRAC=0.2
export JS_TOPUP=shell JS_FREEZE_SHELLS=2 JS_START_MODE=recon JS_NPILOT=8
unset JS_START_FILE
G=$1; shift
NS=${J6_NS:-1000}; BURN=${J6_BURN:-400}
for t in "$@"; do
  if [ -f "$LOGD/joint_summary_r${t}.json" ]; then
    echo "[gpu $G] recon seed $t already done, skipping"; continue
  fi
  echo "[gpu $G] starting recon realization $t at $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$G HEFT_TRUTH_SEED=$t JS_NOISE_SEED=$t JS_TAG=r$t \
    timeout 7200 python heft_p3_1_joint_sampler.py $NS 8 $BURN > $LOGD/j6_t$t.log 2>&1
  echo "[gpu $G] recon seed $t exit=$? at $(date +%H:%M:%S)"
done
echo "[gpu $G] worker done"
