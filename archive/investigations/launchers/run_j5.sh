#!/bin/bash
# J5 driver: N realizations, each a fresh truth field AND fresh noise, 4-way GPU-parallel.
# Each chain starts at its OWN truth field (no JS_START_FILE) displaced by the shell-selective
# top-up, so basin identity is correct by construction -- see heft_p3_1_j5_coverage.py's SCOPE note.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/global/u1/c/cjacobus/LocalPM/investigations
export LOGD=$SCRATCH/hyppm_runs/heft_p3_1_logs FLATDIR_OUT=$LOGD
export HEFT_RES=64 HEFT_BOXSIZE=200.0 HEFT_BUDGET_FRAC=0.2
export JS_TOPUP=shell JS_FREEZE_SHELLS=2
unset JS_START_FILE
N=${1:-30}; NS=${2:-800}; BURN=${3:-300}; NGPU=${4:-4}
for t in $(seq 1 $N); do
  g=$(( (t-1) % NGPU ))
  CUDA_VISIBLE_DEVICES=$g HEFT_TRUTH_SEED=$t JS_NOISE_SEED=$t \
    timeout 7200 python heft_p3_1_joint_sampler.py $NS 8 $BURN > $LOGD/j5_t$t.log 2>&1 &
  if [ $(( t % NGPU )) -eq 0 ]; then wait; echo "batch through truth seed $t done"; fi
done
wait
echo "all $N realizations done"
