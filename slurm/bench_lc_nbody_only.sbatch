#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q debug -N 1 --gpus-per-node 4 -t 00:30:00 -J nbody-only
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-nbody-only-%j.out
# 2026-11-04: the mosaic chunk's N-body alone (bench_lc_nbody_only.py), for the comparison with pmwd; one configuration per GPU
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false
B="LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8"
R=/global/u1/c/cjacobus/LocalPM/results
env $B CUDA_VISIBLE_DEVICES=0 BENCH_C=512 LH_MF=1 BENCH_TAG=_c512_convf_mf1 python bench_lc_nbody_only.py > $R/bench-nbody-c512-mf1.log 2>&1 &
env $B CUDA_VISIBLE_DEVICES=1 BENCH_C=256 LH_MF=2 LH_NP=24 CH_A_INI=0.05 BENCH_TAG=_c256_pyr_mf2_np24 python bench_lc_nbody_only.py > $R/bench-nbody-c256-mf2-np24.log 2>&1 &
env $B CUDA_VISIBLE_DEVICES=2 BENCH_C=256 LH_MF=2 BENCH_TAG=_c256_pyr_mf2_np12 python bench_lc_nbody_only.py > $R/bench-nbody-c256-mf2-np12.log 2>&1 &
env $B CUDA_VISIBLE_DEVICES=3 BENCH_C=256 LH_MF=1 BENCH_TAG=_c256_convf_mf1 python bench_lc_nbody_only.py > $R/bench-nbody-c256-mf1.log 2>&1 &
wait
for f in c512-mf1 c256-mf2-np24 c256-mf2-np12 c256-mf1; do echo "== $f"; grep -E '^\{|Error|Trace|RESOURCE' $R/bench-nbody-$f.log | cut -c1-500 | tail -2; done
