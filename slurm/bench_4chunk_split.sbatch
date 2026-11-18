#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 00:45:00 -J hyppm-bench-4chunk-split
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-4chunk-split-%j.out
# 2026-10-20: (1) the mosaic equivalence gate on ONE group of 4 GPUs (LH_NDEV=4: exercises the per-shard transfers and the
# device-split IC coarse stages) against the 1-GPU reference anch_heft_tsc; (2) the 2 x 2 x 1 Gpc/h 4-chunk forward + gradient.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date +%T) gate (C = 128, NDEV = 4)"
env LH_NCH=2 LH_NDEV=4 LH_ALLOC=platform XLA_PYTHON_CLIENT_PREALLOCATE=false LH_TRACER=heft CH_PM_ORDER=3 \
    python gate_lc_speed_equivalence.py compare memfix4_heft_tsc 2>&1 | grep -E "^rep|^(g|m|ge):|forward .* gradient|Error"
for split in ${BENCH_SPLITS:-1 0}; do
  log=/global/u1/c/cjacobus/LocalPM/results/bench-4chunk-split-${SLURM_JOB_ID}-split${split}.log
  echo "=== $(date +%T) LH_IC_SPLIT=$split  (full log $log)"
  env LH_IC_SPLIT=$split LH_IC=fftfree LH_PROF=1 LH_TRACER=heft LH_HEFT_MODE=combined CH_PM_ORDER=3 LH_NCH=2 LH_NZ=1 LH_NDEV=4 \
      BENCH_C=512 BENCH_B=32 BENCH_TAG=_4ch_fftfree_combined_split${split}_fg /usr/bin/time -v python bench_lc_chunk512_full.py > $log 2>&1
  grep -E "^rep|^\[ic\]|\[checksum\]|\[sections\]|RESOURCE|Error|Maximum resident" $log | grep -v "^E10"
done
