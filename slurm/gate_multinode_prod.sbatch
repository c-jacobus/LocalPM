#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J gate-mnode
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-multinode-prod-%j.out
# 2026-11-18 (user: "get the multi-node hosting working and production ready ... using the new production DiffPM versions"): regression gate
# of the multi-process paths at the CURRENT defaults (HYPPM_PHYSICS=diffpm, three-level IC, cascade, B 16, ghost default, HEFT potential FoG)
# with the two host-overhead fixes of the same day: the job-wide split of the IC's global coarse stages (LH_IC_GSPLIT, hyppm/ic/coarse_dist.py)
# and the device-side halo fold / unfold (LH_FOLD_DEV, shard.*.post_dev / pre_dev). A 2 x 2 x 2 mosaic of C = 128 + B 16 tiles, global seeded
# noise + cotangent (bench_5gpc_mosaic.py BENCH_GATE=1), each layout's assembled galaxy / matter / noise gradient vs a ONE-process reference
# made first in the same job. Run-to-run floor of this gate (2026-11-14): g 6.6e-6, ge 4.3e-4 (float32 gradient).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc LH_NCH=2 LH_NZ=2 BENCH_C=128 BENCH_B=16 BENCH_NPASS=1 BENCH_GATE=1 LH_DIST=1 LH_RECOMPUTE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
F="5gpc|\[ic\] global|Error|error|Traceback|assert|RESOURCE"
J=${SLURM_JOB_ID}
R=${REF:-ref_$J}            # REF=<tag>: reuse a reference made earlier at the same defaults
cmp() { LH_DIST=0 JAX_PLATFORMS=cpu python bench_5gpc_mosaic.py --compare $1 $R > /dev/null 2>&1; python -c "import json; d=json.load(open('../results/gate_block_frame_$1_vs_$R.json')); print('   vs ref:', ' '.join(f'{k} {d[k][\"rel_rms\"]:.2e}' for k in ('g','m','ge')))"; }
one() {  # tag, srun args, extra env
  local t=$1; shift; local sa=$1; shift
  echo "=== $(date +%T) $t: $sa $*"
  env "$@" srun $sa python bench_5gpc_mosaic.py $t 2>&1 | grep -E "$F" | grep -E "r0|\[ic\]|Error|error|Traceback|assert|RESOURCE" | grep -v "matter field" | cut -c1-220 | sort -u | head -8
}
[ -n "${REF:-}" ] || one ref_$J "-N 1 -n 1 --ntasks-per-node=1 -c 128 --gpus-per-node=4" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1
one b222_new_$J "-N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-node=4" LH_FRAME=block LH_PGRID=2,2,2 LH_NDEV=1 LH_GPU_PER_PROC=1
cmp b222_new_$J
one b221_old_$J "-N 1 -n 4 --ntasks-per-node=4 -c 32 --gpus-per-node=4" LH_FRAME=block LH_PGRID=2,2,1 LH_NDEV=1 LH_GPU_PER_PROC=1 LH_FOLD_DEV=0 LH_IC_GSPLIT=0
cmp b221_old_$J
one s2_new_$J "-N 2 -n 2 --ntasks-per-node=1 -c 128 --gpus-per-node=4" LH_FRAME=slab LH_NDEV=1 LH_GPU_PER_PROC=1
cmp s2_new_$J
one s2x4_new_$J "-N 2 -n 2 --ntasks-per-node=1 -c 128 --gpus-per-node=4" LH_FRAME=slab LH_NDEV=4 LH_LOCAL_GPUS=4
cmp s2x4_new_$J
echo "=== $(date +%T) done"
