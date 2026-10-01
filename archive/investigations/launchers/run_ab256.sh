#!/bin/bash
# Wait for the two barrier arms to release the GPUs, then run the RES=256 A/B:
#   arm P  chunk_infer_parallel.py   -- elliptic solves INSIDE each periodic patch (the status quo)
#   arm G  chunk_infer_globalpsi.py  -- the same dynamics with both elliptic solves on the WHOLE box
# Everything else identical: same truth, same buffer, same N_P, same optimizer, same mock protocol.
set -u
PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
cd /global/u1/c/cjacobus/LocalPM/investigations

while pgrep -u "$USER" -f "[b]arrier_two_basins.py" > /dev/null; do sleep 20; done
echo "arms released the GPUs at $(date)"

mkdir -p ..//pscratch/sd/c/cjacobus/hyppm_results/cip256 ..//pscratch/sd/c/cjacobus/hyppm_results/gp256
CUDA_VISIBLE_DEVICES=0,1 HYPPM_OUT=..//pscratch/sd/c/cjacobus/hyppm_results/cip256 \
  CI_RES=256 CI_BUF=32 CI_NP=8 CI_ITERS=30 "$PY" chunk_infer_parallel.py > /tmp/cip256.log 2>&1 &
CUDA_VISIBLE_DEVICES=2,3 HYPPM_OUT=..//pscratch/sd/c/cjacobus/hyppm_results/gp256 \
  CG_RES=256 CG_BUF=32 CG_NP=8 CG_ITERS=30 "$PY" chunk_infer_globalpsi.py > /tmp/gp256.log 2>&1 &
wait
echo "RES=256 A/B finished at $(date)"
