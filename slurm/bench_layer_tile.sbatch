#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 7
#SBATCH --gpus-per-node=4
#SBATCH -J bench-layer-tile
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-layer-tile-%j.out
# 2026-11-20: the 25-rank 5 x 5 x 1 Gpc/h layer of C = 512 + B 16 tiles (slurm/bench_layer_mnode.sbatch: 20.8 / 21.4 s per tile forward /
# gradient on 2026-11-19; a tile alone 4.9 / 8.1 s), in the hyperion environment, by arm (ARMS, two fit in 30 minutes):
#   jax    today's defaults (jax.distributed, device fold)
#   mpi    LH_TRANSPORT=mpi (host-staged MPI under the same frames)
#   mpipl  LH_TRANSPORT=mpi + LH_PAINT_LOCAL=1 (no output halo exchange: fold = crop)
#   mpiplir  ... + HYPPM_IC_IR=1 (band-refit coarse: 13 screened poles instead of 20)
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HYPPM_PHYSICS=diffpm CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=5 LH_NZ=1 LH_OBSZ=0.5 LH_NDEV=1 LH_DIST=1
export LH_RECOMPUTE=1 LH_FRAME=block BENCH_GRAD=1 BENCH_NPASS=2 LH_LC_STOP=1 LH_PROF=1
cd /global/u1/c/cjacobus/LocalPM/investigations
L=/pscratch/sd/c/cjacobus/hyppm_runs/bench_5gpc_mosaic
for arm in ${ARMS:-jax mpi}; do
  S="srun -n 25 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1"
  case $arm in
    jax) X="LH_GPU_PER_PROC=1"; S="srun -n 25 --ntasks-per-node=4 -c 32 --gpus-per-node=4";;
    mpi) X="LH_TRANSPORT=mpi";;
    mpipl) X="LH_TRANSPORT=mpi LH_PAINT_LOCAL=1";;
    mpiplir) X="LH_TRANSPORT=mpi LH_PAINT_LOCAL=1 HYPPM_IC_IR=1";;
    mpipllr) X="LH_TRANSPORT=mpi LH_PAINT_LOCAL=1 LH_LR_FRAME=1";;
    mpipllrf) X="LH_TRANSPORT=mpi LH_PAINT_LOCAL=1 LH_LR_FRAME=1 LH_BWD_SPLIT=0 LH_LCCACHE_PARK=0";;
    mpipllrir) X="LH_TRANSPORT=mpi LH_PAINT_LOCAL=1 LH_LR_FRAME=1 HYPPM_IC_IR=1";;
  esac
  echo "=== $(date +%T) arm $arm ($X)"
  env $X $S python bench_5gpc_mosaic.py layer1120_$arm > $L/layer1120_${arm}_${SLURM_JOB_ID}.log 2>&1
  grep -E "\[ic\] global|\[ic\] IR" $L/layer1120_${arm}_${SLURM_JOB_ID}.log | head -2
  grep -E "^\[5gpc r(0|12)\] pass|^\[r(0|12)\] \[prof\]|Error|Traceback|assert|RESOURCE|Segmentation|bad_alloc" $L/layer1120_${arm}_${SLURM_JOB_ID}.log | grep -v " 0\.0s \|grpc\|GRPC" | cut -c1-200 | head -70
  grep -E "^\[5gpc r[0-9]+\] pass 1" $L/layer1120_${arm}_${SLURM_JOB_ID}.log | awk '{f=$6; g=$9; if (f>mf) mf=f; if (g>mg) mg=g} END {print "   max over ranks pass 1: forward", mf, "gradient", mg}'
done
echo "=== $(date +%T) exit"
