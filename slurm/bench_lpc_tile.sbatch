#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:20:00
#SBATCH -J bench-lpc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-lpc-%j.out
# C = 512 tile, IC-free, BFC, observer at the centre: LH_LP_COARSE 0 / 2 forward-only and forward + gradient (one GPU each). 2026-11-26.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
i=0
for v in "0:1" "2:1" "0:0" "2:0"; do IFS=: read c fo <<< "$v"
  ( CUDA_VISIBLE_DEVICES=$i LH_LP_COARSE=$c BENCH_FWD_ONLY=$fo LH_PROF=1 BENCH_C=512 BENCH_B=16 BENCH_NOIC=1 LH_ALLOC=bfc LH_TRACER=none LH_NCH=1 LH_NZ=1 \
      LH_NDEV=1 LH_DEVCACHE=full CH_GHOST=16 LH_OBSZ=0.5 BENCH_TAG=_noic_bfc_lpc${c}_fo${fo} python bench_lc_chunk512_full.py 2>&1 | grep -E 'sections|Traceback' | sed "s/^/[lpc $c fo $fo] /" ) &
  i=$((i + 1))
done
wait
