#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 5
#SBATCH --gpus-per-node=4
#SBATCH -J vis-banner-hr
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-banner-hr-%j.out
# 2026-11-22: data for the publication-resolution banner_lightcone / banner_lightcone_thick (visualizations/, render cell
# /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/cell_banner_lightcone.py at 1200 dpi):
#   * lightcone_plane_hr: the full z = 0 plane to r = 8650 h^-1 Mpc at 0.98 h^-1 Mpc pixels (2x finer than lightcone_plane), 4 ranks, one per node
#   * lightcone_plane_alt1t5hr: the zoom's alt1 cluster slab (169, 32, 0), 100 h^-1 Mpc, 5 h^-1 Mpc thick, 0.03125 h^-1 Mpc pixels, n_r = 96
#     (sub-point spacing 0.020 < the pixel: a coarser n_r hatches the voids, job 61743534)
# One rank per node (each holds the whole 5 x 5 model on the host); env as the other vis_* launchers (the data so far was made there).
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
B=/pscratch/sd/c/cjacobus/hyppm_runs/visualizations
P="VIS_GEOM=plane VIS_H=8650 VIS_NO=17716 VIS_TAG=lightcone_plane_hr"
Z="VIS_GEOM=plane VIS_CENTER=169,32,0 VIS_H=50 VIS_NO=3200 VIS_NR=96 VIS_T=5.0 VIS_TAG=lightcone_plane_alt1t5hr VIS_MEAN_TOL=30"
rm -f $B/lightcone_plane_hr_part*.npz $B/lightcone_plane_alt1t5hr_part*.npz
N=($(scontrol show hostnames $SLURM_JOB_NODELIST))
for r in 0 1 2 3; do
  srun -N 1 -n 1 -w ${N[$r]} --gpus-per-node=4 --overlap env CUDA_VISIBLE_DEVICES=0 VIS_RANK=$r VIS_NRANK=4 $P \
    python visualizations/make_data_lightcone_cube.py > results/vis-banner-hr-${SLURM_JOB_ID}-plane-r$r.log 2>&1 &
done
srun -N 1 -n 1 -w ${N[4]} --gpus-per-node=4 --overlap env CUDA_VISIBLE_DEVICES=0 VIS_RANK=0 VIS_NRANK=1 $Z \
  python visualizations/make_data_lightcone_cube.py > results/vis-banner-hr-${SLURM_JOB_ID}-zoom.log 2>&1 &
wait
grep -h "\[vis\] forward" results/vis-banner-hr-${SLURM_JOB_ID}-*.log | cut -c1-120
env JAX_PLATFORMS=cpu $P VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py 2>&1 | grep -v "^\[calib\]" | tail -n 3
env JAX_PLATFORMS=cpu $Z VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py 2>&1 | grep -v "^\[calib\]" | tail -n 3
