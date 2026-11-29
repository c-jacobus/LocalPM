#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J onion-bench
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-bench-%j.out
# Timing PROTOCOL for the graded onion (DIFFPM_DESIGN.md 20.4, 2026-11-26): one tier per job, timing mode, THREE passes (median of the two warm),
# BFC + IC-window cache + coarse long-range source, 4 x A100-80GB; the node's GPU clocks / power limits and CPU model are recorded.
# TIER, TAGX from --export. -> results/onion_timing_graded_tier<TIER><TAGX>.json
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=bfc LH_FWD_ICW_CACHE_GIB=30
cd /global/u1/c/cjacobus/LocalPM/investigations
hostname; nvidia-smi --query-gpu=name,clocks.max.sm,clocks.sm,power.limit,temperature.gpu --format=csv,noheader; grep -m1 'model name' /proc/cpuinfo
ON_TIMING_TAG=${TAGX:-} ON_LAYOUT=graded ON_C=320,320,320,384 ON_NDEV=4 ON_TIMING=1 ON_REPS=3 LH_PROF=1 ON_CHECK=0 ON_TIERS=$((TIER + 1)) ON_START=$TIER \
  ON_LOAD_STATE=1 ON_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/onion/graded ON_ENV0='{"HYPPM_IC_LEVELS": "2"}' python onion_forward.py 2>&1 \
  | grep -E 'pass [0-9]|Traceback|RESOURCE' | grep -v sections
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader
