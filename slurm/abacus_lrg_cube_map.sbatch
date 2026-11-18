#!/bin/bash
#SBATCH --job-name=hyppm-lrgcube
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q shared
#SBATCH -n 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lrgcube-%j.out
# Our MAP on the ATLAS Wiener filter's own data (abacus_lrg_cube_map.py); STAGES="calib map" by default.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
for st in ${STAGES:-calib map}; do
  echo "=== $(date) stage $st on $(hostname) ==="
  python abacus_lrg_cube_map.py $st || { echo "stage $st failed"; exit 1; }
done
echo "=== $(date) done ==="
