#!/bin/bash
#SBATCH --job-name=hyppm-hmc-mosaic
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 12:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/hmc-mosaic-%j.out
#
# Overnight HMC through the CHUNKED split-gravity model (investigations/chunk_hmc_mosaic.py):
# a 2x2x1 mosaic of 500 Mpc/h chunks (1000 x 1000 x 500 Mpc/h at dx = 1.953, 320^3 local grids with
# 62.5 Mpc/h buffers), one chunk per GPU; Wiener constrained-realisation start; multiscale likelihood
# warm-up (exact after 50 accepts); dual-averaged step, frozen after 60 exact-target iterations.
# Smoke-tested on an interactive node: 12.6 s forward + 19.9 s gradient warm, ~3.4 min compile,
# needs XLA_PYTHON_CLIENT_ALLOCATOR=platform (the chunk backward wants one 17 GiB temporary).
# State and six-panel movie frames are written every iteration, so the time limit ending the chain
# loses nothing; render afterwards with
#   python investigations/anneal_six_panel_render.py $SCRATCH/hyppm_runs/ms_msl_movie_mosaic_c256_wf movie
#
#   sbatch slurm/chunk_hmc_mosaic_overnight.sbatch

set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_WADAPT=15       # adaptation window in iterations, scaled with L (MULTISCALE_RESULTS sec 8.6)
export CH_KERNEL=gauss
export CH_LOS=1           # line of sight along y (in-plane): the movie slab contains it
export CH_MASS=probe      # taper-matched mass from THIS model's level Fishers (probe_fisher.py, 2026-09-26);
                          # the RES=128 file ratio ("taper") does not transfer to larger geometries
cd /global/u1/c/cjacobus/LocalPM/investigations

echo "=== $(date) starting chunked HMC, 2x2x1 x 500 Mpc/h ==="
#        run   C   B  N_ITER L  EPS0  N_SCALE TAG
# L = 40 (trajectory length ~1): best at equal gradient budget in the C=64 sweep (sec 8.6); warm-up to
# 12.5 accepts (N_SCALE 0.005) as there. ~14 min per iteration at C=256 -> ~50 iterations in 12 h.
# v2 (2026-09-26): probe mass, float64 U/kinetic (dH was quantised at ~4 nats), step exploration capped
# at 2x the largest accepted step (the v1 run lost 47 min to dH ~ 2e7 proposals at 10-20x eps0)
srun -n 1 -G 4 $PY -m hyppm.lightcone.chunk_hmc_mosaic run 256 32 60 40 0.02 0.005 mosaic_c256_L40_v2
echo "=== $(date) exit $? ==="
