#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J sweep-timing
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/sweep-steps-timing-%j.out
# 2026-11-09: the N-body-only cost (bench_lc_nbody_only.py, C = 256 + 32, warm) of the same 20 configurations; one GPU per stream.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
B="LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 BENCH_C=256 CH_A_INI=0.1"
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/sweep_logs; mkdir -p $O
run_list() {
  local G=$1; shift
  while [ $# -gt 0 ]; do
    local N=$1 M=$2 P=$3; shift 3
    local E="$B LH_NP=$N LH_MF=$M"; [ "$P" = on ] && E="$E LH_PGD=on LH_PGD_KIND=loop LH_PGD_K=$(( N / 2 ))" || E="$E LH_PGD=off"
    env $E CUDA_VISIBLE_DEVICES=$G BENCH_TAG=_sweep_np${N}_mf${M}_pgd${P} python bench_lc_nbody_only.py > $O/t_np${N}_mf${M}_pgd${P}.log 2>&1 || echo "FAILED t np$N mf$M pgd$P"
    echo "timed np$N mf$M pgd$P $(date +%H:%M)"
  done; }
run_list 0 24 2 off  4 1 off  12 1 on  16 1 off  8 2 on &
run_list 1 24 2 on   4 1 on   12 2 off 16 1 on   8 1 off &
run_list 2 16 2 off  24 1 off 12 2 on  4 2 off   8 1 on &
run_list 3 16 2 on   24 1 on  12 1 off 4 2 on    8 2 off &
wait
