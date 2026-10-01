#!/bin/bash
#SBATCH --job-name=hyppm-lc-hmcfit
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 24:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmcfit-%j.out
#
# Lightcone HMC fit, 1 x 1 x 0.5 Gpc/h plane (4 chunks of 500 Mpc/h = one GPU group, ~30 s per gradient),
# FFT-free ICs, Wiener CR start (user default), Gaussian multiscale warm-up, and the MASS the working anneal
# uses: M = 1 + F_fd(k) T_w(k) (LH_FISHER=fd: finite-difference shell Fisher = the full Hessian at the start;
# the Gauss-Newton probe mass is 250-6000x larger far from the optimum and the super-box chain with it
# stalled). L = 20 (~10 min per iteration), step exploration capped, float64 energies.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_WADAPT=15 CH_KERNEL=gauss LH_NP=16 LH_IC=fftfree LH_NCH=2 LH_FISHER=fd
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) lightcone HMC fit, 1x1x0.5 Gpc/h ==="
#        run  C   B  N_ITER L  EPS0  N_SCALE TAG
srun -n 1 -G 4 python -m hyppm.lightcone.lightcone_hmc_mosaic run 256 32 200 20 0.005 0.005 lchmc_nch2_ff
echo "=== $(date) exit $? ==="
