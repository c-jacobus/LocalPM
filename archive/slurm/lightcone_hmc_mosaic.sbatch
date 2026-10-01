#!/bin/bash
#SBATCH --job-name=hyppm-lc-hmc
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 12:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmc-mosaic-%j.out
#
# Lightcone-native HMC (investigations/lightcone_hmc_mosaic.py): 4x4x1 plane of 125 Mpc/h chunks
# (500 x 500 x 125 Mpc/h, dx = 1.953, 16 chunks in 4 staggered pmap groups), observer at the centre,
# data = the redshift-space LIGHTCONE galaxy field inside r <= 250 Mpc/h (radial RSD + FoG, evolved
# collapse tracer, Poisson noise on the lightcone's own abundance). Wiener CR start, Gaussian
# multiscale warm-up, taper-matched mass on the lightcone's own Fisher. Gradient checked vs FD
# (6.9e-4, float32 floor), crossing adjoint unit-tested (<1e-7, float64). 6.6 s per forward+gradient
# warm -> ~5 min per L = 40 iteration.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_WADAPT=15 CH_KERNEL=gauss
export LH_NCH=4 LH_NP=16 LH_PAD=1     # NON-periodic: 750x750x375 Mpc/h super-box around the active slab
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) lightcone HMC, 4x4x1 x 125 Mpc/h ==="
#        run  C  B  N_ITER L  EPS0 N_SCALE TAG
# v2 (2026-09-26): super-box geometry, sandwich mass from this model's probe-measured level Fishers,
# unobserved-block updates every 2nd iteration, float64 energies, capped step exploration
srun -n 1 -G 4 $PY lightcone_hmc_mosaic.py run 64 32 170 40 0.005 0.005 lcsb_c64_L40_v2
echo "=== $(date) exit $? ==="
