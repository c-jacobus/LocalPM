#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:25:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J vis-banner-tsc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-banner-tsc-%j.out
# 2026-11-25: TSC-deposited twin of lightcone_plane_alt1t5hr (same slab, pixels, n_r; VIS_DEPOSIT=tsc) for the banner zoom's
# dense-core variant (the render blends it in above a density threshold).
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
B=/pscratch/sd/c/cjacobus/hyppm_runs/visualizations
Z="VIS_GEOM=plane VIS_CENTER=169,32,0 VIS_H=50 VIS_NO=3200 VIS_NR=96 VIS_T=5.0 VIS_DEPOSIT=tsc VIS_TAG=lightcone_plane_alt1t5hr_tsc VIS_MEAN_TOL=30"
rm -f $B/lightcone_plane_alt1t5hr_tsc_part*.npz
env CUDA_VISIBLE_DEVICES=0 VIS_RANK=0 VIS_NRANK=1 $Z python visualizations/make_data_lightcone_cube.py > results/vis-banner-tsc-${SLURM_JOB_ID}-zoom.log 2>&1
grep -h "\[vis\] forward" results/vis-banner-tsc-${SLURM_JOB_ID}-zoom.log | cut -c1-120
env JAX_PLATFORMS=cpu $Z VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py 2>&1 | grep -v "^\[calib\]" | tail -n 3
