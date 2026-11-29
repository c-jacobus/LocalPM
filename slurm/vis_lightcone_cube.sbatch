#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-cube
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-cube-%j.out
# 2026-11-19: data for visualizations/Visualizations.ipynb (lightcone_cube): the disk's light cone duplicated to the 10^3 (Gpc/h)^3
# cube, top-front-right octant cut away, six surfaces sliced; 2LPT crossings beyond chi(a = 0.1) (make_data_lightcone_cube.py).
# 4 ranks (584 tile x copy evaluations, ~146 each), ONE per node: a rank of the whole 5 x 5 model peaks at ~217 GB of host memory (two per node
# OOM-killed one, job 61633096). Then the host-side merge with the absolute checks.
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
rm -f /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/lightcone_cube_part*.npz
N=($(scontrol show hostnames $SLURM_JOB_NODELIST))
run() {  # node rank gpu
  srun -N 1 -n 1 -w $1 --gpus-per-node=4 --overlap env CUDA_VISIBLE_DEVICES=$3 VIS_RANK=$2 VIS_NRANK=4 \
    python visualizations/make_data_lightcone_cube.py > results/vis-lightcone-cube-${SLURM_JOB_ID}-r$2.log 2>&1 &
}
run ${N[0]} 0 0; run ${N[1]} 1 0; run ${N[2]} 2 0; run ${N[3]} 3 0
wait
grep -h "\[vis\] \(forward\|rank\)" results/vis-lightcone-cube-${SLURM_JOB_ID}-r*.log
VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py
