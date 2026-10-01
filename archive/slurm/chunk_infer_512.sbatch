#!/bin/bash
#SBATCH --job-name=hyppm-chunk512
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/chunk512-%j.out
#
# Domain-decomposed MAP on the full 1 Gpc/h box at RES=512: eight 500 Mpc/h cores
# (256^3 cells each) + a 32-cell buffer -> 320^3 patches, four at a time across the node's
# GPUs via `jax.pmap`, then the convergence animation.
#
# NOTE ON THIS FILE: `slurm/gate.sbatch` in this repo is written for Sherlock (`ml devel
# python/3.12.1`, `-p gpu`) and does NOT work here. This project has since moved to NERSC
# Perlmutter, where the environment is a conda env on $PSCRATCH and the GPU flags are
# `-C gpu -G n`. Do not copy the older file's header.
#
#   sbatch slurm/chunk_infer_512.sbatch

set -uo pipefail

export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HYPPM_OUT=/global/u1/c/cjacobus/LocalPM/results

cd /global/u1/c/cjacobus/LocalPM/investigations

# RES=512 global, 2x2x2 cores of 500 Mpc/h, 32-cell buffer -> 320^3 patches.
# Measured at RES=256 (192^3 patches): 178 s for 16 iterations on 4 GPUs. The 512 run is
# (320/192)^3 = 4.6x the work per chunk plus 2x the CFL substeps, so budget ~1-2 h.
export CI_RES=512 CI_BUF=32 CI_NP=8 CI_ITERS=16 CI_CHUNK=400000

echo "=== $(date) starting chunked MAP, RES=${CI_RES} ==="
srun -n 1 -G 4 $PY chunk_infer_parallel.py
rc=$?
echo "=== $(date) inference exit ${rc} ==="

if [ $rc -eq 0 ]; then
  srun -n 1 -G 1 $PY chunk_infer_render.py 3
  echo "=== $(date) render done ==="
fi
exit $rc
