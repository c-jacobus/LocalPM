#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 7
#SBATCH --gpus-per-node=4
#SBATCH -J bench-layer
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-layer-mnode-%j.out
# 2026-11-18 (multi-node production work): the 5 x 5 x 1 Gpc/h layer of C = 512 tiles on 25 processes, one GPU each (shard.BlockFrame, as
# bench_block_mosaic.sbatch of 2026-11-14: 32 / 38 s per tile forward / gradient there vs ~5 / 8 s for one tile alone), at TODAY's production
# defaults (diffpm physics, three-level IC, cascade, B 16, default ghost), with the host-overhead fixes ON (LH_IC_GSPLIT auto, LH_FOLD_DEV 1)
# and OFF (both 0) on the same nodes. LH_PROF=1: per-section times of rank 0 and rank 12.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=5 LH_NZ=1 LH_OBSZ=0.5 LH_NDEV=1 LH_GPU_PER_PROC=1 LH_DIST=1
export LH_RECOMPUTE=1 LH_FRAME=block BENCH_GRAD=1 BENCH_NPASS=2 LH_LC_STOP=1 LH_PROF=1
cd /global/u1/c/cjacobus/LocalPM/investigations
L=/pscratch/sd/c/cjacobus/hyppm_runs/bench_5gpc_mosaic
for arm in ${ARMS:-new old}; do
  if [ $arm = new ]; then X="LH_IC_GSPLIT=auto LH_FOLD_DEV=1"; else X="LH_IC_GSPLIT=0 LH_FOLD_DEV=0"; fi
  echo "=== $(date +%T) arm $arm ($X)"
  env $X srun -n 25 --ntasks-per-node=4 -c 32 --gpus-per-node=4 python bench_5gpc_mosaic.py layer1118_$arm > $L/layer1118_${arm}_${SLURM_JOB_ID}.log 2>&1
  grep -E "\[ic\] global" $L/layer1118_${arm}_${SLURM_JOB_ID}.log | head -1
  grep -E "^\[5gpc r(0|12)\] pass|^\[r(0|12)\] \[prof\]|Error|Traceback|assert|RESOURCE" $L/layer1118_${arm}_${SLURM_JOB_ID}.log | grep -v " 0\.0s " | cut -c1-200 | head -90
  grep -E "^\[5gpc r[0-9]+\] pass 1" $L/layer1118_${arm}_${SLURM_JOB_ID}.log | awk '{f=$6; g=$9; if (f>mf) mf=f; if (g>mg) mg=g} END {print "   max over ranks pass 1: forward", mf, "gradient", mg}'
done
echo "=== $(date +%T) exit"
