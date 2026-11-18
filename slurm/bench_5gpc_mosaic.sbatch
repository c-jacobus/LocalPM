#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 5
#SBATCH --gpus-per-node=4
#SBATCH -J ours-5gpc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-5gpc-mosaic-%j.out
# 2026-11-14 (user: "actually run timings on the 5 Gpc cube for ours and DISCO-DJ, see how much our mosaic helps us"): the REAL 5 x 5 x 5 Gpc/h
# mosaic (125 tiles of C = 512 + 16, full production model, observer at the centre) end to end on 5 nodes, one rank per x-column of tiles
# (investigations/bench_5gpc_mosaic.py). LH_NDEV=1: a rank's 25 tiles do not split into groups of 4, so each rank drives ONE GPU (GPU-h below
# counts used GPUs only). STOP=1: production chunk-wise lightcone stop; STOP=0: every tile all 8 steps (= a z = 0 snapshot cube's cost).
# 2026-11-14 (after the first launch): the full 5^3 cube runs FORWARD only (GRAD=0, no caches: 25 tiles x 9 GiB of caches per rank exceed a node's
# 256 GB host RAM); the gradient runs per z-LAYER (NZ=1, OBSZ = observer offset in tiles: 0.5 centre layer, 1.5, 2.5; layers are symmetric).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_DIST=1 LH_NCH=5 LH_NZ=${NZ:-5} LH_OBSZ=${OBSZ:-0.5} BENCH_GRAD=${GRAD:-1} LH_NDEV=1 LH_RECOMPUTE=1 LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_LC_STOP=${STOP:-1}
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date +%T) STOP=$LH_LC_STOP NZ=$LH_NZ OBSZ=$LH_OBSZ GRAD=$BENCH_GRAD"
srun -N 5 --ntasks-per-node=1 --gpus-per-node=4 python bench_5gpc_mosaic.py ${TAG:-ours5gpc_stop$LH_LC_STOP} 2>&1 | grep -E "5gpc|dist\]|Error|Traceback|RESOURCE|assert|memory|File \"|line [0-9]"
echo "=== $(date +%T) exit $?"
