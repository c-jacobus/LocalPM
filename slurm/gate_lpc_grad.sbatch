#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J gate-lpc-grad
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-lpc-grad-%j.out
# Finite-difference gradient gate of LH_LP_COARSE=2 (smooth directions, C = 256 mosaic, production B = 16 / ghost 16), with and without. 2026-11-26.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
for c in 0 2; do
  LH_LP_COARSE=$c GATE_SUF=_lpc$c GATE_B=16 CH_GHOST=16 LH_LR=lptbc python gate_lc_grad_fd_smooth.py 2>&1 | grep -E 'dir|rel|Traceback|Error' | tail -8 | sed "s/^/[lpc $c] /"
done
