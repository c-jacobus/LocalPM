#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -t 01:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J sweep-fields
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/sweep-steps-fields-%j.out
# 2026-11-09 (user: "perform a sweep on only our model on Step count in [4,8,12,16,24], 1x and 2x Resolution, and with/without in-loop PGD"):
# matched-IC fields on Quijote fid. #0 (fid512): one C = 512 + 24 open chunk, G = 8, CIC long-range source, 2LPT at a = 0.1; 2x = the pyramid
# short range (QH_MF=2 QH_PYR=1.2); in-loop PGD = force form g 0.6 on the second half of the steps (QH_PGDL_K = NP / 2; production 12 -> 6).
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
BASE="QH_RES=512 QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_C=512 QH_NDEV=1 QH_LPORD=2 QH_LRSRC=convf QH_AINI=0.1"
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/sweep_logs; mkdir -p $O
cfg() {   # NP MF PGD -> env
  local E="$BASE QH_NP=$1"; [ "$2" = 2 ] && E="$E QH_MF=2 QH_PYR=1.2"; [ "$3" = on ] && E="$E QH_PGDL=f QH_PGDL_A=0.6 QH_PGDL_K=$(( $1 / 2 ))"; echo "$E"; }
run_list() {  # GPU then triples
  local G=$1; shift
  while [ $# -gt 0 ]; do
    local N=$1 M=$2 P=$3; shift 3; local E; E=$(cfg $N $M $P); local L=$O/np${N}_mf${M}_pgd${P}
    env $E CUDA_VISIBLE_DEVICES=$G python quijote_hr_matched_forward.py run fid512 > $L.run.log 2>&1 || echo "FAILED run np$N mf$M pgd$P"
    env $E JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare fid512 > $L.cmp.log 2>&1 || echo "FAILED compare np$N mf$M pgd$P"
    echo "done np$N mf$M pgd$P $(date +%H:%M)"
  done; }
run_list 0 24 2 off  4 1 off  12 1 on  16 1 off  8 2 on &
run_list 1 24 2 on   4 1 on   12 2 off 16 1 on   8 1 off &
run_list 2 16 2 off  24 1 off 12 2 on  4 2 off   8 1 on &
run_list 3 16 2 on   24 1 on  12 1 off 4 2 on    8 2 off &
wait
