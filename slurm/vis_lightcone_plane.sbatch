#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-plane
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-plane-%j.out
# 2026-11-20: data for visualizations/Visualizations.ipynb (lightcone_plane): the disk's light cone duplicated periodically, sliced on the
# full horizontal plane through the observer out to r = 8650 h^-1 Mpc (z ~ 100; 2LPT crossings beyond chi(a = 0.1)), for the
# light-travel-distance disk (visualizations/make_data_lightcone_cube.py, VIS_GEOM=plane). 4 ranks, ONE per node (host memory), then
# the merge with the absolute checks.
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export VIS_GEOM=plane VIS_H=8650 VIS_NO=8858 VIS_TAG=lightcone_plane
rm -f /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/lightcone_plane_part*.npz
N=($(scontrol show hostnames $SLURM_JOB_NODELIST))
run() {  # node rank gpu
  srun -N 1 -n 1 -w $1 --gpus-per-node=4 --overlap env CUDA_VISIBLE_DEVICES=$3 VIS_RANK=$2 VIS_NRANK=4 \
    python visualizations/make_data_lightcone_cube.py > results/vis-lightcone-plane-${SLURM_JOB_ID}-r$2.log 2>&1 &
}
run ${N[0]} 0 0; run ${N[1]} 1 0; run ${N[2]} 2 0; run ${N[3]} 3 0
wait
grep -h "\[vis\] \(forward\|rank\)" results/vis-lightcone-plane-${SLURM_JOB_ID}-r*.log
VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py
