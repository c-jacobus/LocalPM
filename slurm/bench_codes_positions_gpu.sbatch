#!/bin/bash
#SBATCH --job-name=bench-pos-gpu
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-pos-gpu-%j.out
# 2026-11-03: the GPU codes of the code audit rerun on the shared Quijote IC with their final particles kept in lattice order
# (bench_codes_matched_ic.py BENCH_POS_DIR), one per GPU, outputs to a fresh dir so the audit's records are untouched.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_gal BENCH_POS_DIR=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_gal/pos
L=$BENCH_OUT/logs; mkdir -p $L $BENCH_POS_DIR
CUDA_VISIBLE_DEVICES=0 python bench_codes_matched_ic.py pmwd 1 16 0 > $L/pmwd16.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python bench_codes_matched_ic.py pmwd 1 63 1 > $L/pmwd63.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 python bench_codes_matched_ic.py jaxpm 64 > $L/jaxpm64.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 JAX_ENABLE_X64=1 python bench_map2map_matched_ic.py > $L/map2map.log 2>&1 &
wait
for f in pmwd16 pmwd63 jaxpm64 map2map; do echo "== $f"; grep -v -i warning $L/$f.log | grep '"tag"\|Error\|Traceback' | cut -c1-200 | tail -2; done
ls -la $BENCH_POS_DIR
