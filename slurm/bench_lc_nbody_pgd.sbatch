#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J nbody-pgd
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-nbody-pgd-%j.out
# 2026-11-09: the mosaic chunk's N-body alone with PGD off / in-loop (loop) / gain bank, C = 256 + 32, 1x, 12 steps, one arm per GPU
# (the same configuration as slurm/bench_lc_nbody_only.sbatch's c256-mf1 arm; the jupyter node read 2.6x slower absolute times)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
B="LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 BENCH_C=256 LH_MF=1"
R=/global/u1/c/cjacobus/LocalPM/results
env $B CUDA_VISIBLE_DEVICES=0 LH_PGD=off BENCH_TAG=_c256_convf_mf1_pgdoff python bench_lc_nbody_only.py > $R/bench-nbody-pgdoff.log 2>&1 &
env $B CUDA_VISIBLE_DEVICES=1 LH_PGD=on LH_PGD_KIND=loop BENCH_TAG=_c256_convf_mf1_pgdloop python bench_lc_nbody_only.py > $R/bench-nbody-pgdloop.log 2>&1 &
env $B CUDA_VISIBLE_DEVICES=2 LH_PGD=on LH_PGD_KIND=bank BENCH_TAG=_c256_convf_mf1_pgdbank python bench_lc_nbody_only.py > $R/bench-nbody-pgdbank.log 2>&1 &
wait
for f in pgdoff pgdloop pgdbank; do echo "== $f"; grep -E '^\{|Error|Trace|RESOURCE' $R/bench-nbody-$f.log | cut -c1-400 | tail -2; done
