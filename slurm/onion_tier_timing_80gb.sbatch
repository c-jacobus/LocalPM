#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J onion-tier80
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-tier80-%j.out
# One tier of the R = 5 Gpc/h graded light cone (onion_forward.py ON_LAYOUT=full), warm IC-free timing on 4 x A100-80GB from the saved
# hand-over state (DIFFPM_DESIGN.md 20.2): TIER = 0..3, CORES = ON_C (tile core per tier). Two passes, section timers, async host assembly.
# -> results/onion_timing_full_tier<TIER>_80gb<tag>.json
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=${LH_ALLOC:-bfc} LH_FWD_ICW_CACHE_GIB=${LH_FWD_ICW_CACHE_GIB:-30}   # 2026-11-26: BFC on 80 GB (harness f.lc -30%), IC-window cache
cd /global/u1/c/cjacobus/LocalPM/investigations
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
ON_C=$CORES ON_TIMING_TAG=_80gb${TAGX:-} ON_LAYOUT=full ON_NDEV=4 ON_TIMING=1 ON_REPS=2 LH_PROF=1 ON_CHECK=0 ON_TIERS=$((TIER + 1)) ON_START=$TIER \
  ON_LOAD_STATE=1 ON_ENV0='{"HYPPM_IC_LEVELS": "2"}' python onion_forward.py 2>&1 | grep -E '^\[onion|memory layout|Traceback|Error|RESOURCE|line [0-9]+, in' | grep -v cuInit
