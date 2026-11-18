#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J gate-block
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-block-frame-%j.out
# 2026-11-14 (user: "build out the multi-host harness and submit short debug jobs to test it"): shard.BlockFrame regression gate. A 2 x 2 x 2
# mosaic of C = 128 + B 16 tiles (full production model) on 4 processes, ONE GPU each, as three process grids (2,2,1) (2,1,2) (1,2,2) + a
# 2-process SlabFrame, each vs the single-process reference gate_gref_slab (made on one GPU; its own rerun differs from it by g 6.6e-6 /
# ge 4.3e-4 = the run-to-run floor). Global seeded noise + cotangent, owned blocks saved and assembled (bench_5gpc_mosaic.py --compare).
# One process per GPU: every process sees all 4 GPUs and binds its own (LH_GPU_PER_PROC=1, dist.init); --gpus-per-task=1 broke NCCL (job 61329194).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_NCH=2 LH_NZ=2 LH_NDEV=1 BENCH_C=128 BENCH_NPASS=1 BENCH_GATE=1 LH_DIST=1 LH_GPU_PER_PROC=1 LH_RECOMPUTE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
F="5gpc|Error|Traceback|assert|RESOURCE"
for g in ${GRIDS:-2,2,1 2,1,2 1,2,2}; do
  t=g4_${g//,/}
  echo "=== $(date +%T) block grid $g"
  LH_FRAME=block LH_PGRID=$g srun -n 4 --ntasks-per-node=4 --gpus-per-node=4 python bench_5gpc_mosaic.py $t 2>&1 | grep -E "$F" | grep -E "r0|Error|Traceback|assert|RESOURCE" | cut -c1-250
  python bench_5gpc_mosaic.py --compare $t gref_slab 2>/dev/null | tr -d '\n ' ; echo
done
[ "${SLAB:-1}" = 1 ] || { echo "=== done (no slab)"; exit 0; }
echo "=== $(date +%T) slab P=2"
LH_FRAME=slab srun -n 2 --ntasks-per-node=2 --gpus-per-node=4 python bench_5gpc_mosaic.py g2_slab 2>&1 | grep -E "$F" | grep -E "r0|Error|Traceback|assert" | cut -c1-250
python bench_5gpc_mosaic.py --compare g2_slab gref_slab 2>/dev/null | tr -d '\n '; echo
echo "=== $(date +%T) done"
