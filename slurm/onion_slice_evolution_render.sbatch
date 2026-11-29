#!/bin/bash
#SBATCH -A nyx
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH -J onion-slice-render
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-slice-render-%j.out
# 2026-11-27 (user: "a 30 second animation of the central slice at 2048 resolution in the inner 200 Mpc/h from a=0.01 to now"): renders
# the 2048-per-Gpc/h tier's time-resolved centre slab (run dir slice2048_movie: slurm/onion_slice2048_movie_debug.sbatch; submit with --dependency=afterok:<that job>).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/visualizations
MOV_TIME_DIR=/pscratch/sd/c/cjacobus/hyppm_runs/onion/slice2048_movie MOV_TIER=3 MOV_HALF=100 MOV_DUR=30 MOV_PROCS=120 \
  python make_movie_onion_slice_evolution.py 2>&1 | grep -v -e colorspacious -e "t = (C"
echo "done $(date)"
