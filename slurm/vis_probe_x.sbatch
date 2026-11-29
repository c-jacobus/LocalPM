#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:15:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J vis-probe-x
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-probe-x-%j.out
# 2026-11-20: diagnostic for the sphere shell's empty rings at the tangent points: one 2 x 2 mosaic tile with the observer at base
# x = 5000 (tile face on the shell's tangent point x_rel = -5000, z ~ 4); saves the crossing positions near that face.
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/probe
CUDA_VISIBLE_DEVICES=0 VIS_PROBE_X=1 VIS_BULK=/pscratch/sd/c/cjacobus/hyppm_runs/visualizations/probe VIS_TAG=probe VIS_TILES=2 VIS_H=6400 \
  VIS_NO=512 VIS_FORCE_OBS=${VIS_FORCE_OBS:-5000,500,500} VIS_PROBE_X0=${VIS_PROBE_X0:-0} python visualizations/make_data_lightcone_cube.py
