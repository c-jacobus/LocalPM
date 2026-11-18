#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 01:00:00 -J hyppm-bench-4chunk-ic
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-4chunk-ic-%j.out
# 2026-10-20: the forward to z = 0 of a 2 x 2 x 1 Gpc/h volume -- 4 chunks of C = 512 (+32) sharing one IC, one chunk per GPU
# (LH_NDEV=4, one pmap group; needs the 80 GB A100s: on 40 GB nodes the IC pass 2 alone (34 GiB temp) OOMs) -- with FFT ICs (one global synthesis on GPU 0, host mode: the FFT path has no device mode)
# against FFT-free ICs (production device mode). HEFT (BFC allocator), TSC N-body with the block kernels, forward only.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
for alloc in ${BENCH_ALLOCS:-auto platform}; do for ic in ${BENCH_ICS:-fftfree fft}; do for mode in ${BENCH_HEFT_MODES:-channels}; do
  log=/global/u1/c/cjacobus/LocalPM/results/bench-4chunk-ic-${SLURM_JOB_ID}-${alloc}-${ic}-${mode}.log
  echo "=== $(date +%T) LH_ALLOC=$alloc LH_IC=$ic LH_HEFT_MODE=$mode  (full log $log)"
  env LH_ALLOC=$alloc LH_IC=$ic LH_PROF=1 LH_TRACER=heft LH_HEFT_MODE=$mode CH_PM_ORDER=3 LH_NCH=2 LH_NZ=1 LH_NDEV=4 \
      BENCH_C=512 BENCH_B=32 BENCH_FWD_ONLY=1 BENCH_TAG=_4ch_${ic}_${mode}_${alloc}_4gpu /usr/bin/time -v python bench_lc_chunk512_full.py > $log 2>&1
  grep -E "^rep|\[sections\]|\[alloc\]|device-resident|IC abs|RESOURCE|Error|Maximum resident" $log
  grep -q "^rep" $log || { echo "--- traceback tail:"; grep -v "^E1020" $log | tail -40; }
done; done; done
