#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-disk
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-disk-%j.out
# 2026-11-19: data for visualizations/Visualizations.ipynb (lightcone_disk): the production DiffPM light cone on a 5 x 5 Gpc/h
# mosaic of C = 512 tiles, observer at the corner, Lagrangian mid-plane kept (visualizations/make_data_lightcone_disk.py).
# One GPU; a full node for the host memory (the jupyter allocation's 57 GB cgroup OOM-killed it: 13 GB noise + 2 x 13 GB fields).
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES=0 python visualizations/make_data_lightcone_disk.py
