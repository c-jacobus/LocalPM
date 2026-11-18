#!/bin/bash
#SBATCH --job-name=bench-2x-gpu
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-2x-gpu-%j.out
# 2026-11-04 (user: "benchmark against the other competing codes, pmwd, JaxPM in time and memory on Gpc box at matched
# resolution"): 1 Gpc/h, 512^3 particles, the 2x (1024^3) force mesh, Quijote fiducial #0's own phases; one code per GPU. BFC
# allocator (no preallocation) so memory_stats gives the peak; records in BENCH_OUT=bench_codes_2x.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_2x
L=$BENCH_OUT/logs; mkdir -p $L
CUDA_VISIBLE_DEVICES=0 python bench_codes_matched_ic.py pmwd 2 16 0 > $L/pmwd_m2_n16.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python bench_codes_matched_ic.py pmwd 2 24 0 > $L/pmwd_m2_n24.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 python bench_codes_matched_ic.py jaxpm 16 2 > $L/jaxpm_m2_n16.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 python bench_codes_matched_ic.py jaxpm 24 2 > $L/jaxpm_m2_n24.log 2>&1 &
wait
for f in pmwd_m2_n16 pmwd_m2_n24 jaxpm_m2_n16 jaxpm_m2_n24; do echo "== $f"; grep -v -i warning $L/$f.log | grep '"tag"\|Error\|Traceback\|failed' | cut -c1-400 | tail -3; done
