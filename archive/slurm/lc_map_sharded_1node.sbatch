#!/bin/bash
#SBATCH --job-name=hyppm-lc-shmap1
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 24:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-shmap1-%j.out
# The sharded (lean-memory) lightcone MAP anneal on ONE node: sbatch --export=ALL,LH_NCH=6 ...  (3x3x0.5 Gpc/h)
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=16 LH_NCH=${LH_NCH:-6} LH_NZ=${LH_NZ:-1} LH_RECOMPUTE=1
export LA_STOPS=12 LA_RAMP=0.6 LA_MHIST=${LA_MHIST:-4} LA_ITERS=${LA_ITERS:-90}
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lcmap_nch${LH_NCH}_sharded}
# resume automatically from a previous (interactive or batch) run of the same TAG: per-rank state every 5 its
SD=/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_$TAG/state
if [ -f $SD/it_r0.json ]; then
  export LA_RESUME=$SD LA_IT0=$(python -c "import json; print(json.load(open('$SD/it_r0.json'))['it'])")
  echo "resuming $TAG from iteration $LA_IT0"
fi
srun -n 1 -G 4 python lightcone_map_sharded.py 256 32 $TAG
echo "=== $(date) exit $? ==="
