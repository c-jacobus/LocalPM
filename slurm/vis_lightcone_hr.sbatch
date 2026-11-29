#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:25:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-hr
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-hr-%j.out
# 2026-11-21: the high-resolution (1024 per Gpc/h) resimulation of the cube figure's second zoom (visualizations/make_data_lightcone_hr.py).
# VIS_HR_MODE=standalone (default) | nested. One A100; a full node for the host memory.
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
srun -N 1 -n 1 --gpus-per-node=4 env CUDA_VISIBLE_DEVICES=0 VIS_HR_MODE=${VIS_HR_MODE:-standalone} VIS_BLOCK_HALF=${VIS_BLOCK_HALF:-0} python visualizations/make_data_lightcone_hr.py
