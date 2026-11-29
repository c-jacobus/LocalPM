#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:20:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-zoom
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-cube-zoom-%j.out
# 2026-11-20: the zoom inset of lightcone_cube: a 500 h^-1 Mpc cube around the observer, same octant cut, 0.5 h^-1 Mpc pixels,
# n_r = 8, 2 h^-1 Mpc slice (visualizations/make_data_lightcone_cube.py; 4 tile x copy evaluations). One rank, one node (host memory).
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export VIS_H=250 VIS_NO=1000 VIS_NR=8 VIS_T=2 VIS_TAG=lightcone_cube_zoom VIS_MEAN_TOL=0.25
rm -f /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/lightcone_cube_zoom_part*.npz
# job 61673439 ran this in the batch step and was OOM-killed (the full 5 x 5 model peaks at 214-233 GB of the node's 251): run it as an
# srun step like the production jobs (malloc arena cap tried, no effect)
export VIS_RSS_LOG=10 VIS_PROBE=1
srun -N 1 -n 1 --gpus-per-node=4 env CUDA_VISIBLE_DEVICES=0 VIS_RANK=0 VIS_NRANK=1 python visualizations/make_data_lightcone_cube.py
VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py
