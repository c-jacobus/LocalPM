#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J ab2048prep
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/abacus-2048-prep-%j.out
# 2026-11-20 (P3M sec 13.9): Abacus c000 ph000 2048^3 IC for the sub-volume harness -- a full node for its 256 GB host memory (CPU FFTs)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=128
free -g | head -2
python abacus_2048_prep.py
