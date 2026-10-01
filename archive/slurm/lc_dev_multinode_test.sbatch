#!/bin/bash
#SBATCH --job-name=hyppm-lc-devtest4
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 01:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-devtest4-%j.out
# 4-node test of the FAST path (device-resident mode auto -> lite/full, Illinois crossing, forward-only line
# search) under LH_DIST=1 before the queued 4-node production uses it:
#   (1) gate: the sharded driver's full-objective gradient vs central FD (C = 128 -- a slab must be >= the 105-cell halo --; 4 x 4 x 1 chunks: one
#       group per rank);
#   (2) the production shape (C = 256, 8 x 8 x 2 chunks, 8 groups per rank): setup + one anneal iteration,
#       per-node GPU memory logged every 5 s.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=16 LH_DIST=1 LH_IC=fftfree LH_RECOMPUTE=1
cd /global/u1/c/cjacobus/LocalPM/investigations
OUT=/global/u1/c/cjacobus/LocalPM/results
srun -N 4 --ntasks-per-node=1 --overlap bash -c 'while true; do echo "$(hostname) $(date +%s) $(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | tr "\n" " ")"; sleep 5; done' > $OUT/lc-devtest4-${SLURM_JOB_ID}-gpumem.txt 2>&1 &
MON=$!
echo "=== $(date) (1) gradient gate, C = 128 ==="
LH_NCH=4 LH_NCAL=2 LA_CHECK=1 srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 128 32 devtest4_check
echo "=== $(date) exit $? ==="
echo "=== $(date) (2) production shape, C = 256, 8 x 8 x 2: setup + 1 iteration ==="
rm -rf /pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_devtest4_prod
LH_NCH=8 LH_NZ=2 LH_NCAL=1 LA_SMOKE=1 LA_ITERS=1 LA_STOPS=12 LA_RAMP=0.6 LA_MHIST=4 \
  srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 256 32 devtest4_prod
echo "=== $(date) exit $? ==="
kill $MON
awk '{m=0; for(i=4;i<=NF;i+=2) if($i>m) m=$i; if(m>M[$1]) M[$1]=m; T[$1]=$3} END {for (h in M) print h, "peak GPU MiB", M[h], "of", T[h]}' $OUT/lc-devtest4-${SLURM_JOB_ID}-gpumem.txt
