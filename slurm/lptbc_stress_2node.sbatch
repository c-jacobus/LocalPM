#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -t 02:30:00
#SBATCH -J lptbc-2node
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/lptbc-stress-2node-%j.out
# 2026-10-22: LH_LR=lptbc on the slab-sharded multi-node path (never run before): 2 x 2 x 2 chunks of C = 512 + 32 on 2 nodes
# (each rank owns a 1 x 2 x 2 column, one chunk per GPU), the production MAP driver (mock, 3 iterations), global then lptbc:
# U at iteration 0, per-iteration wall, health checks. Logs: /pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress/
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=12 LH_DIST=1 LH_NCH=2 LH_NZ=2 LH_RECOMPUTE=1 LH_IC=fftfree LH_TRACER=heft LH_DEVCACHE=lite
export LA_ITERS=3 LA_SMOKE=1 LA_MASS_REFRESH= LA_AUTORESUME=0 LA_STRIDE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
O=/pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress; mkdir -p $O
echo "=== $(date) lptbc on 2 nodes: $SLURM_JOB_NODELIST"
for lr in global lptbc; do
  echo "=== n2_$lr $(date +%T)"; t0=$SECONDS
  srun -N 2 --ntasks-per-node=1 --gpus-per-node=4 env LH_LR=$lr python lightcone_map_sharded.py 512 32 lptbc_stress_2n_c512_$lr > $O/n2_$lr.log 2>&1
  echo "    exit $? wall $((SECONDS-t0)) s"
  grep -E "\[shard\]|\[build\] long range|WARNING|\[pm\]|^it [0-9]|\[anneal\] start|kurt|A outside|setup|Traceback|Error" $O/n2_$lr.log | tail -14
done
echo "=== $(date) done"
