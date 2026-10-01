#!/bin/bash
#SBATCH --job-name=hyppm-lc-hmcsmk
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmcsmk-%j.out
# smoke test of the HMC-fit path (LH_FISHER=fd, FFT-free ICs, periodic plane) at C = 64, 2 x 2 chunks
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_WADAPT=15 CH_KERNEL=gauss LH_NP=16 LH_IC=fftfree LH_NCH=2 LH_FISHER=fd
cd /global/u1/c/cjacobus/LocalPM/investigations
srun -n 1 -G 4 python lightcone_hmc_mosaic.py run 64 32 3 3 0.005 0.005 smoke_hmcfit_c64
echo "=== $(date) exit $? ==="
