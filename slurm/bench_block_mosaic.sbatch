#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 7
#SBATCH --gpus-per-node=4
#SBATCH -J block-mosaic
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-block-mosaic-%j.out
# 2026-11-14 (user: "build out the multi-host harness and submit short debug jobs to test it"): the production C = 512 + B 16 mosaic (full model)
# on shard.BlockFrame, ONE process per GPU (NT tasks over the job's nodes; 7 nodes = 28 GPUs for 25 ranks). NZ=1 OBSZ=0.5: the 5 x 5 x 1 Gpc/h
# layer, 1 tile per GPU; NZ=5: the 5^3 cube on grid (5,5,1) = 5 tiles per GPU. GRAD=0 forward only.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_NCH=5 LH_NZ=${NZ:-1} LH_OBSZ=${OBSZ:-0.5} LH_NDEV=1 LH_GPU_PER_PROC=1 LH_DIST=1
export LH_RECOMPUTE=1 LH_FRAME=block BENCH_GRAD=${GRAD:-1} BENCH_NPASS=${NPASS:-2} LH_LC_STOP=${STOP:-1}
[ -n "${PGRID:-}" ] && export LH_PGRID=$PGRID
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date +%T) NT ${NT:-25} NZ $LH_NZ OBSZ $LH_OBSZ GRAD $BENCH_GRAD STOP $LH_LC_STOP"
srun -n ${NT:-25} --ntasks-per-node=4 --gpus-per-node=4 python bench_5gpc_mosaic.py ${TAG:-block_layer} 2>&1 | grep -E "5gpc|prof|Error|Traceback|assert|RESOURCE|File \"|line [0-9]" | grep -vE "peer|Barrier"; true
echo "=== $(date +%T) exit"
