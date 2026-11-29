#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-tilelocal
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-tile-local-%j.out
# 2026-11-20: DIFFPM_DESIGN.md section 14 steps 3 + 4a together -- LH_PAINT_LOCAL=1 (fold = crop, unfold = zero pad: no output halo exchange)
# on LH_TRANSPORT=mpi, 8 one-GPU ranks (block 2,2,2) against a ONE-process reference of the SAME local-painting model; 2 x 2 x 2 tiles of
# C = 128 + B 16, HEFT (the harness of gate_multinode_prod.sbatch). Also with the IR level on (HYPPM_IC_IR=1), its own reference.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HYPPM_PHYSICS=diffpm LH_DIST=1 LH_PAINT_LOCAL=1
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=2 LH_NZ=2 BENCH_C=128 BENCH_B=16 BENCH_NPASS=1 BENCH_GATE=1 LH_RECOMPUTE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
E="Error|error|Traceback|Segmentation|assert|Killed|RESOURCE"
F="5gpc|\[ic\] global|\[ic\] IR|\[dist\]|$E"
J=${SLURM_JOB_ID}
cmp() { LH_DIST=0 JAX_PLATFORMS=cpu python bench_5gpc_mosaic.py --compare $1 $2 > /dev/null 2>&1; python -c "import json; d=json.load(open('../results/gate_block_frame_$1_vs_$2.json')); print('   vs ref:', ' '.join(f'{k} {d[k][\"rel_rms\"]:.2e}' for k in ('g','m','ge')))"; }
one() {  # tag, srun args, extra env
  local t=$1; shift; local sa=$1; shift
  echo "=== $(date +%T) $t: $sa $*"
  env "$@" srun $sa python bench_5gpc_mosaic.py $t 2>&1 | grep -E "$F" | grep -E "r0|rank 0|\[ic\]|$E" | grep -v "matter field\|grpc\|GRPC\|coordination" | cut -c1-220 | sort -u | head -10
}
R1="-N 1 -n 1 --ntasks-per-node=1 -c 128 --gpus-per-node=4"
R8="-N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1"
one plref_$J "$R1" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1
one plmpi_$J "$R8" LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1
cmp plmpi_$J plref_$J
one plirref_$J "$R1" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1 HYPPM_IC_IR=1
one plirmpi_$J "$R8" LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1 HYPPM_IC_IR=1
cmp plirmpi_$J plirref_$J
echo "=== $(date +%T) done"
