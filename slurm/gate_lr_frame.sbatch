#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-lrframe
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-lr-frame-%j.out
# 2026-11-21: LH_LR_FRAME=1 (the long-range source on a coarse frame, neighbour exchange instead of the global array + allreduce) on
# LH_TRANSPORT=mpi, 8 one-GPU ranks (block 2,2,2) against a ONE-process reference at the defaults; then with LH_PAINT_LOCAL=1 as well
# against the one-process local-painting reference. 2 x 2 x 2 tiles of C = 128 + B 16, HEFT.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HYPPM_PHYSICS=diffpm LH_DIST=1
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=2 LH_NZ=2 BENCH_C=128 BENCH_B=16 BENCH_NPASS=1 BENCH_GATE=1 LH_RECOMPUTE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
E="Error|error|Traceback|Segmentation|assert|Killed|RESOURCE"
F="5gpc|\[ic\] global|long-range source|\[dist\]|$E"
J=${SLURM_JOB_ID}
cmp() { LH_DIST=0 JAX_PLATFORMS=cpu python bench_5gpc_mosaic.py --compare $1 $2 > /dev/null 2>&1; python -c "import json; d=json.load(open('../results/gate_block_frame_$1_vs_$2.json')); print('   vs ref:', ' '.join(f'{k} {d[k][\"rel_rms\"]:.2e}' for k in ('g','m','ge')))"; }
one() {
  local t=$1; shift; local sa=$1; shift
  echo "=== $(date +%T) $t: $*"
  env "$@" srun $sa python bench_5gpc_mosaic.py $t 2>&1 | grep -E "$F" | grep -E "r0|rank 0|\[ic\]|\[build\]|$E" | grep -v "matter field\|grpc\|GRPC\|coordination" | cut -c1-200 | sort -u | head -8
}
R1="-N 1 -n 1 --ntasks-per-node=1 -c 128 --gpus-per-node=4"
R8="-N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1"
one lrref_$J "$R1" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1
one lrmpi_$J "$R8" LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1 LH_LR_FRAME=1
cmp lrmpi_$J lrref_$J
one lrplref_$J "$R1" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1 LH_PAINT_LOCAL=1
one lrplmpi_$J "$R8" LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1 LH_LR_FRAME=1 LH_PAINT_LOCAL=1
cmp lrplmpi_$J lrplref_$J
echo "=== $(date +%T) done"
