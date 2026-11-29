#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J qhr-multiz
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/qhr-multiz-run-%j.out
# 2026-11-18 (user: T(k) / r(k) vs Quijote 2x at five redshifts): the upgraded forward model (QH_PHYS=diffpm: DiffPM cosmology + BullFrog
# coefficients; convf, CIC long-range source, open tiles from 2LPT at a = 0.1) on the HR sim 0's own phases at RES^3 per Gpc/h, mesh MF,
# NP steps, ending at each z of ZS (QH_ZEND). CFGS = "RES:MF:NP:C:B:G ..." run in sequence, all z of each.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export QH_PHYS=diffpm QH_LPORD=2 QH_LRSRC=convf QH_NDEV=4
cd /global/u1/c/cjacobus/LocalPM/investigations
for cfg in $CFGS; do
  IFS=: read RES MF NP C B G <<< "$cfg"
  for z in ${ZS:-3.0 2.0 1.0 0.5 0}; do
    if [ $z = 0 ]; then unset QH_ZEND; else export QH_ZEND=$z; fi
    echo "=== $(date +%T) RES $RES MF $MF NP $NP C $C B $B G $G z $z"
    QH_RES=$RES QH_MF=$MF QH_NP=$NP QH_C=$C QH_G=$G python quijote_hr_matched_forward.py run 0 $B 2>&1 | grep -E "\[run\] (dynamics total|end epoch)|evolved field|Error|Traceback|RESOURCE"
  done
done
echo "=== done $(date +%T)"
