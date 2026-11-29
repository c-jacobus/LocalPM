#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J uni512-c512
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-uni512-c512-%j.out
# Ours at uniform 512 per Gpc/h with 512-cell tiles in the multi-GPU harness (user, 2026-11-24: "try ours with the 512^3 chunks/tiles uniform
# vs DISCO-DJ"): onion_forward.py ON_LAYOUT=uni512big (4 Gpc/h box, 2048^3, 64 tiles of 512 + 16 + 16), one distance class per job
# (CLS = name:LH_OBSZ; d = (0.5 - OBSZ) x 4 Gpc/h from the observer), two passes (pass 1 warm), section timers on. The 576^3 windows
# do not fit a 40 GB card (15.4 GiB request on GPU 0 fails). -> results/onion_timing_uni512big_tier0_c512_<name>.json
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=${LH_ALLOC:-bfc} LH_FWD_ICW_CACHE_GIB=${LH_FWD_ICW_CACHE_GIB:-30}   # 2026-11-26: BFC on 80 GB (harness f.lc -30%), IC-window cache
cd /global/u1/c/cjacobus/LocalPM/investigations
n=${CLS%%:*}; z=${CLS##*:}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ON_C=512 ON_TIMING_TAG=_c512_${n}${TAGX:-} ON_ENV0="{\"LH_OBSZ\": \"$z\"}" ON_LAYOUT=uni512big ON_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/onion/uni512c512 ON_NDEV=4 ON_TIMING=1 ON_REPS=2 \
  LH_PROF=1 ON_CHECK=0 python onion_forward.py 2>&1 | grep -E '^\[onion|memory layout|Traceback|Error|RESOURCE|line [0-9]+, in' | grep -v cuInit
