#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 00:20:00 -J hyppm-probe-icmem
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/probe-4chunk-icmem-%j.out
# 2026-10-20: what is resident on each GPU before the FFT-free IC's pass-2 kernel (33.96 GiB temp) in the 2 x 2 x 1 Gpc/h 4-chunk
# forward that OOMs there (bench-4chunk-ic-60044473): LH_IC_MEMPROBE prints per-device bytes and the largest live arrays.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
env LH_IC_MEMPROBE=1 LH_ALLOC=platform LH_IC=fftfree LH_TRACER=heft CH_PM_ORDER=3 LH_NCH=2 LH_NZ=1 LH_NDEV=4 \
    BENCH_C=512 BENCH_B=32 BENCH_FWD_ONLY=1 BENCH_TAG=_probe python bench_lc_chunk512_full.py 2>&1 | grep -v "^E1020" | grep -E "memprobe|build|Error" 
