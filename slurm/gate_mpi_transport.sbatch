#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-mpitr
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-mpi-transport-%j.out
# 2026-11-20: step 4a of DIFFPM_DESIGN.md section 14 -- LH_TRANSPORT=mpi (mpi4py, host-staged; no jax.distributed) under the existing frames,
# collectives and job-wide coarse split, in the hyperion environment. (1) frames / allreduce against known answers; (2) the coarse split;
# (3) the production multi-process gate (slurm/gate_multinode_prod.sbatch's harness): 2 x 2 x 2 tiles of C = 128 + B 16, HEFT, the assembled
# galaxy / matter / noise gradient of 8 one-GPU MPI ranks vs a ONE-process reference, and the same layout on the JAX transport for timing.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HYPPM_PHYSICS=diffpm LH_DIST=1
cd /global/u1/c/cjacobus/LocalPM
M="srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1"
E="Error|error|Traceback|Segmentation|assert|Killed|RESOURCE"
echo "=== $(date +%T) frames, 8 MPI ranks"
LH_TRANSPORT=mpi $M python tests/diffpm/mpi_frames_check.py 2>&1 | grep -E "\[mpif r0|FAIL|$E" | cut -c1-220
echo "=== $(date +%T) coarse split, 8 MPI ranks"
LH_TRANSPORT=mpi $M python tests/diffpm/coarse_dist_check.py 2>&1 | grep -E "\[coarse_dist r0|FAIL|$E" | cut -c1-220
cd investigations
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=2 LH_NZ=2 BENCH_C=128 BENCH_B=16 BENCH_NPASS=1 BENCH_GATE=1 LH_RECOMPUTE=1
F="5gpc|\[ic\] global|\[dist\]|$E"
J=${SLURM_JOB_ID}
R=ref_$J
cmp() { LH_DIST=0 JAX_PLATFORMS=cpu python bench_5gpc_mosaic.py --compare $1 $R > /dev/null 2>&1; python -c "import json; d=json.load(open('../results/gate_block_frame_$1_vs_$R.json')); print('   vs ref:', json.dumps({k: (round(v, 9) if isinstance(v, float) else v) for k, v in d.items()})[:600])"; }
one() {  # tag, srun args, extra env
  local t=$1; shift; local sa=$1; shift
  echo "=== $(date +%T) $t: $sa $*"
  env "$@" srun $sa python bench_5gpc_mosaic.py $t 2>&1 | grep -E "$F" | grep -E "r0|rank 0|\[ic\]|$E" | grep -v "matter field" | cut -c1-220 | sort -u | head -10
}
one ref_$J "-N 1 -n 1 --ntasks-per-node=1 -c 128 --gpus-per-node=4" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1
one b222_mpi_$J "-N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1" LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1
cmp b222_mpi_$J
one b222_jax_$J "-N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-node=4" LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1 LH_GPU_PER_PROC=1
cmp b222_jax_$J
echo "=== $(date +%T) done"
