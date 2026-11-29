#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node=4
#SBATCH -J codes-sphere
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-codes-sphere-%x-%j.out
# The R = 5 Gpc/h light-cone volume at uniform 512 per Gpc/h, every periodic tile of a GPU PM code actually evolved (user, 2026-11-26: "Run the
# uniform-512 lightcones with the other GPU codes for real, don't extrapolate"). investigations/bench_codes_sphere.py; one worker per GPU.
# CODE / CORE / NSTEP from --export. Sum: python bench_codes_sphere.py sum -> results/bench_codes_sphere_r5.json
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
# ALLOC=bfc (default since 2026-11-26): JAX's BFC pool, as every code-comparison timing (DISCO-DJ measured 2x slower per tile on the platform
# allocator: 4.5 vs 2.3 s); ALLOC=platform for the old behaviour
if [ "${ALLOC:-bfc}" = platform ]; then export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform; else export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.9}; fi
[ "$CODE" = jaxpm ] && export PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2
cd /global/u1/c/cjacobus/LocalPM/investigations
NW=$((SLURM_NNODES * 4))
echo "=== $(date +%T) $CODE core $CORE nstep $NSTEP on $NW GPUs"
srun -N $SLURM_NNODES --ntasks-per-node=4 --gpus-per-task=1 bash -c "python bench_codes_sphere.py $CODE $CORE $NSTEP \$SLURM_PROCID $NW" 2>&1 | grep -E "sphere|Error|RESOURCE|Traceback" | grep -E "done|finite|Error|RESOURCE|Traceback"
python bench_codes_sphere.py sum
echo "=== $(date +%T) exit"
