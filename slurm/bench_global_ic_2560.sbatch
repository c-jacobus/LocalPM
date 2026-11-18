#!/bin/bash
#SBATCH -A nyx
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:25:00
#SBATCH -J gic-2560
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-global-ic-2560-%j.out
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH OMP_NUM_THREADS=256
cd /global/u1/c/cjacobus/LocalPM/investigations
python bench_global_ic_2560.py
