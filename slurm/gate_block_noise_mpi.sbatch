#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J gate-bn-mpi
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-block-noise-mpi-%j.out
# DIFFPM_DESIGN.md 21.4: block-owned on-demand noise on MPI ranks (LH_TRANSPORT=mpi). 2 x 2 x 2 tiles of C = 128 + B 16, HEFT, the gate harness
# (bench_5gpc_mosaic.py BENCH_GATE=1): 4 one-GPU ranks (block frame 2,2,1 and slab frame) with BENCH_BN=1 (every rank its LocalView, the gradient
# reduced onto the owners by BlockGrad.owned) vs ONE process on the same noise as an owned ARRAY (BENCH_BN=arr) and as block noise (BN=1).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HYPPM_PHYSICS=diffpm CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=2 LH_NZ=2 BENCH_C=128 BENCH_B=16 BENCH_NPASS=1 BENCH_GATE=1 LH_RECOMPUTE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
J=${SLURM_JOB_ID}
E="Error|error|Traceback|Segmentation|assert|Killed|RESOURCE"
one() { local t=$1; shift; local sa=$1; shift; echo "=== $(date +%T) $t: $*"
  env "$@" srun $sa python bench_5gpc_mosaic.py $t 2>&1 | grep -E "5gpc r0\] pass|$E" | sort -u | head -6; }
cmp() { LH_DIST=0 JAX_PLATFORMS=cpu python bench_5gpc_mosaic.py --compare $1 $2 2>/dev/null | python -c "import json,sys; d=json.load(sys.stdin); print('   $1 vs $2:', {k: d[k]['rel_rms'] for k in ('g','m','ge')})"; }
S1="-N 1 -n 1 -c 128 --gpus-per-node=4"
S4="-N 1 -n 4 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=per_task:1"
one arr_$J "$S1" LH_DIST=0 LH_FRAME=slab LH_NDEV=1 BENCH_BN=arr
one bn_$J "$S1" LH_DIST=0 LH_FRAME=slab LH_NDEV=1 BENCH_BN=1
one bnblk4_$J "$S4" LH_DIST=1 LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,1 LH_NDEV=1 BENCH_BN=1
one arrblk4_$J "$S4" LH_DIST=1 LH_TRANSPORT=mpi LH_FRAME=block LH_PGRID=2,2,1 LH_NDEV=1 BENCH_BN=arr
one bnslab2_$J "-N 1 -n 2 --ntasks-per-node=2 -c 64 --gpus-per-task=1 --gpu-bind=per_task:1" LH_DIST=1 LH_TRANSPORT=mpi LH_FRAME=slab LH_NDEV=1 BENCH_BN=1
cmp bn_$J arr_$J; cmp bnblk4_$J arr_$J; cmp arrblk4_$J arr_$J; cmp bnblk4_$J arrblk4_$J; cmp bnslab2_$J arr_$J
