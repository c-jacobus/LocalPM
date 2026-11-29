#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J root-bnoise
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-root-blocknoise-%j.out
# The graded onion's root tier (2560^3, 256 per Gpc/h) with the noise as a whole-box host array (BN=0) or block-owned on demand (BN=1,
# DIFFPM_DESIGN.md 21.1): host RSS / peak and the warm pass, timing mode, two passes. 2026-11-27.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=bfc LH_FWD_ICW_CACHE_GIB=45
cd /global/u1/c/cjacobus/LocalPM/investigations
hostname
ON_BLOCK_NOISE=$BN ON_BLOCK_CACHE=${BCACHE:-64} ON_TIMING_TAG=_bn$BN ON_LAYOUT=graded ON_C=320,320,320,384 ON_NDEV=4 ON_TIMING=1 ON_REPS=2 LH_PROF=1 \
  ON_CHECK=0 ON_TIERS=1 ON_START=0 ON_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/onion/graded ON_ENV0='{"HYPPM_IC_LEVELS": "2"}' python onion_forward.py 2>&1 \
  | grep -E 'host RSS|pass [01]|Traceback|RESOURCE|Error'
