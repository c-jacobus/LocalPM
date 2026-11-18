#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 01:30:00 -J hyppm-bench-convf
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-convf-layouts-%j.out
# 2026-10-23: the new defaults (LH_FORCE=auto -> convf on the open tile, IC VJP slab rule, CIC long-range source under convf) at the
# production layouts on one node: BGS_ANY 2 x 2 x 1 Gpc/h as 4 x 4 x 2 of C = 256 + 24 (lite, recompute -- the launcher's settings),
# split vs convf; and the same volume as 2 x 2 x 1 of C = 512 + 24 (one chunk per GPU, full device mode). HEFT held (combined).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
export LH_NP=12 LH_NDEV=4 LH_IC=fftfree LH_LR=lptbc CH_GHOST=8 LH_TRACER=heft LH_HEFT_MODE=combined LH_PROF=1
run() { local tag=$1; shift; local log=/global/u1/c/cjacobus/LocalPM/results/bench-convf-layouts-${SLURM_JOB_ID}-$tag.log
  echo "=== $(date +%T) $tag: $*"
  env "$@" BENCH_TAG=_layout_$tag /usr/bin/time -v python bench_lc_chunk512_full.py > $log 2>&1
  grep -E "^rep [12]|^\[build\] chunk force|\[sections\]|RESOURCE|Error|Maximum resident" $log | grep -v "^E10"; }
run c256_442_convf LH_NCH=4 LH_NZ=2 BENCH_C=256 BENCH_B=24 LH_DEVCACHE=lite LH_RECOMPUTE=1
run c256_442_split LH_NCH=4 LH_NZ=2 BENCH_C=256 BENCH_B=24 LH_DEVCACHE=lite LH_RECOMPUTE=1 LH_FORCE=split LH_IC_VJP_SLABS=0
run c512_221_convf LH_NCH=2 LH_NZ=1 BENCH_C=512 BENCH_B=24
