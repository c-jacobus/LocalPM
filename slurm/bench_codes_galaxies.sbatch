#!/bin/bash
#SBATCH --job-name=bench-gal
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-gal-%j.out
# 2026-11-03: HEFT galaxies + matter for every forward of the code audit (bench_codes_galaxies.py), after the position jobs.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform CUDA_VISIBLE_DEVICES=0
for NB in 1e-4 3e-4; do BG_NBAR=$NB BG_TAG=_n$NB /usr/bin/time -v python bench_codes_galaxies.py 2>&1 | grep -v -i "warning" | grep -v "^\s*$" | grep -v "Command being\|Percent\|wall clock\|Average\|Exit status\|Page size\|Socket\|Signals\|Swaps\|File system\|Voluntary\|Involuntary\|Minor\|Major\|Elapsed\|User time\|System time"
done
