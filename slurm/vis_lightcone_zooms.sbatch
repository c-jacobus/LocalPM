#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:25:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J vis-lc-zooms
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-lightcone-zooms-%j.out
# 2026-11-21: the two zoom insets of lightcone_cube (visualizations/make_data_lightcone_cube.py, VIS_NOCUT=1): zoom 1 = the uncut
# 500 h^-1 Mpc cube around the observer; zoom 2 = 25 h^-1 Mpc under the centre of zoom 1's top face. One rank per node (host memory:
# the whole 5 x 5 model per rank), 4 tile x copy evaluations each, then each merge. Zoom 2 at n_r = 96: at 32 the sub-point spacing
# (0.061 h^-1 Mpc) exceeded the 0.05 pixel and hatched the voids (job 61743534). VIS_ZOOMS="2" (with sbatch -N 1) reruns one zoom.
set -u
cd /global/u1/c/cjacobus/LocalPM
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
B=/pscratch/sd/c/cjacobus/hyppm_runs/visualizations
Z1="VIS_NOCUT=1 VIS_H=250 VIS_NO=1000 VIS_NR=8 VIS_T=2 VIS_TAG=lightcone_zoom1 VIS_MEAN_TOL=0.25"
Z2="VIS_NOCUT=1 VIS_CENTER=0,0,237.5 VIS_H=12.5 VIS_NO=500 VIS_NR=96 VIS_T=0.4 VIS_TAG=lightcone_zoom2 VIS_MEAN_TOL=10"
N=($(scontrol show hostnames $SLURM_JOB_NODELIST))
i=0
for z in ${VIS_ZOOMS:-1 2}; do
  eval ZZ=\$Z$z
  rm -f $B/lightcone_zoom${z}_part*.npz
  srun -N 1 -n 1 -w ${N[$i]} --gpus-per-node=4 --overlap env CUDA_VISIBLE_DEVICES=0 VIS_RANK=0 VIS_NRANK=1 $ZZ \
    python visualizations/make_data_lightcone_cube.py > results/vis-lightcone-zooms-${SLURM_JOB_ID}-z$z.log 2>&1 &
  i=$((i + 1))
done
wait
grep -h "\[vis\] \(forward\|rank\)" results/vis-lightcone-zooms-${SLURM_JOB_ID}-z*.log
for z in ${VIS_ZOOMS:-1 2}; do eval ZZ=\$Z$z; env $ZZ VIS_MERGE=1 python visualizations/make_data_lightcone_cube.py; done
