#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-sphere
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-sphere-%j.out
# 2026-11-20: data for visualizations/Visualizations.ipynb (lightcone_sphere): the disk's light cone duplicated periodically to
# 10^3 (Gpc/h)^3, sliced on the r = 5 Gpc/h shell and the two faces of a cut-away quarter (visualizations/make_data_lightcone_sphere.py).
# 4 ranks (563 tile x copy evaluations, ~141 each), ONE per node: a rank of the whole 5 x 5 model peaks at ~217 GB of host memory
# (four on one node: 3 OOM-killed, job 61632464; two per node: 1 killed, job 61633096). Then the host-side merge with the checks.
# Supersedes the maps of jobs 61632464 / 61633096 / 61640777 / 61641452 (TF32 einsum; top-hat slab; missing neighbour copies).
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
rm -f /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/lightcone_sphere_part*.npz
N=($(scontrol show hostnames $SLURM_JOB_NODELIST))
run() {  # node rank gpu
  srun -N 1 -n 1 -w $1 --gpus-per-node=4 --overlap env CUDA_VISIBLE_DEVICES=$3 VIS_RANK=$2 VIS_NRANK=4 \
    python visualizations/make_data_lightcone_sphere.py > results/vis-lightcone-sphere-${SLURM_JOB_ID}-r$2.log 2>&1 &
}
run ${N[0]} 0 0; run ${N[1]} 1 0; run ${N[2]} 2 0; run ${N[3]} 3 0
wait
grep -h "\[vis\] \(forward\|rank\)" results/vis-lightcone-sphere-${SLURM_JOB_ID}-r*.log
VIS_MERGE=1 python visualizations/make_data_lightcone_sphere.py
