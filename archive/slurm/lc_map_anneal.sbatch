#!/bin/bash
#SBATCH --job-name=hyppm-lc-map
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 16:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-map-%x-%j.out
#
# Lightcone MAP anneal (investigations/lightcone_hmc_mosaic.py, LH_MODE=anneal) on the periodic plane of
# NCH x NCH x 1 chunks of 500 Mpc/h (C = 256, dx = 1.953), FFT-free chunked ICs (fftfree_ic_chunked.py),
# coarse L0 long range, host memory mode, observer at the centre, R_obs = half the plane width.
# sec 27 recipe: Wiener CR start, FD shell-Fisher preconditioner x Gaussian taper, L-BFGS, 12 stops over
# 60% of the iterations. Pass the scale:  sbatch --export=ALL,LH_NCH=2 slurm/lc_map_anneal.sbatch
#   LH_NCH=2 (1x1x0.5 Gpc/h, 1 GPU group):  ~1 min/it;   LH_NCH=4 (2x2x0.5): ~2.4 min/it (measured);
#   LH_NCH=6 (3x3x0.5, 9 groups): ~5.5 min/it (smoke-tested, see GRAVITY_SPLIT_RESULTS).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_NP=16 LH_MODE=anneal LH_IC=fftfree LA_STOPS=12 LA_RAMP=0.6
export LH_NCH=${LH_NCH:-4} LA_ITERS=${LA_ITERS:-90}
# host memory: from NCH = 6 the per-group caches no longer fit (smoke test: OOM-killed at 235 GB RSS without)
export LH_RECOMPUTE=${LH_RECOMPUTE:-$([ "$LH_NCH" -ge 6 ] && echo 1 || echo 0)}
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=lcmap_nch${LH_NCH}_ff
echo "=== $(date) MAP anneal NCH=$LH_NCH ($TAG) ==="
srun -n 1 -G 4 python lightcone_hmc_mosaic.py run 256 32 0 0 0.01 0.005 $TAG
echo "=== $(date) exit $? ==="
