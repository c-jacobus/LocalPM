#!/bin/bash
#SBATCH --job-name=hyppm-lc-map4n
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 48:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-map4n-%j.out
#
# Lightcone MAP anneal on a 4 x 4 x 1 Gpc/h plane (8 x 8 x 2 chunks of 500 Mpc/h = 128 chunks, 32 GPU groups,
# 2048^2 x 512 cells), shared among 4 nodes (16 GPUs): one process per node (LH_DIST=1, jax.distributed),
# 8 chunk groups per node, host sums completed by a cross-node psum (dist.py); replicated host state.
# LH_RECOMPUTE=1 regenerates per-group caches in the gradient (host memory), LH_FFT_GPU=1 runs the
# run-level FFTs on GPU 0, LH_NCAL=2 and LA_MHIST=3 bound the host arrays (2.15e9 cells, 8.6 GB each).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=16 LH_MODE=anneal LH_IC=fftfree LA_STOPS=12 LA_RAMP=0.6
export LH_DIST=1 LH_NCH=8 LH_NZ=2 LH_RECOMPUTE=1 LH_FFT_GPU=1 LH_NCAL=2 LA_MHIST=3
export LA_ITERS=${LA_ITERS:-90}
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lcmap_4x4x1_4node}
echo "=== $(date) MAP anneal 4x4x1 Gpc/h on 4 nodes ($TAG) ==="
srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_hmc_mosaic.py run 256 32 0 0 0.01 0.005 $TAG
echo "=== $(date) exit $? ==="
