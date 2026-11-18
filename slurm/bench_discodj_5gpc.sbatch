#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH -J dj-5gpc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-discodj-5gpc-%j.out
# 2026-11-14 (user: "actually run timings on the 5 Gpc cube for ours and DISCO-DJ"): DISCO-DJ's periodic-tile mosaic of the 5 Gpc/h cube, every tile
# evolved, 8 workers (one per GPU, 2 nodes). MODE fwd: 125 tiles of 640^3 (core 512 + 2 x 64), forward + LS tile side; MODE grad: 343 tiles of
# 512^3 (core 384 + 2 x 64), forward + gradient (the 640^3 gradient needs 162 GiB). investigations/bench_discodj_5gpc.py
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
if [ "${ALLOC:-platform}" = platform ]; then export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform; else export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.75}; fi   # ALLOC=bfc: JAX default pool (fairer timing); the 512^3 gradient needs MEMFRAC 0.95
cd /global/u1/c/cjacobus/LocalPM/investigations
if [ "${MODE:-grad}" = fwd ]; then CORE=512; export DJ_GRAD=0; else CORE=384; export DJ_GRAD=1; fi
echo "=== $(date +%T) MODE ${MODE:-grad} core $CORE"
srun -N 2 --ntasks-per-node=4 --gpus-per-task=1 bash -c "python bench_discodj_5gpc.py $CORE 8 \$SLURM_PROCID 8" 2>&1 | grep -E "dj5|Error|RESOURCE|Traceback" | grep -v "): forward" 
echo "=== $(date +%T) exit"
