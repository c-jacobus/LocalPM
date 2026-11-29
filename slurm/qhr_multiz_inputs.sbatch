#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J qhr-inputs
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/qhr-multiz-inputs-%j.out
# 2026-11-18 (user: T(k) / r(k) vs Quijote 2x at five redshifts for the upgraded forward model): the Quijote latin_hypercube_HR sim 0
# (1024^3, its own cosmology) truth at z = 3, 2, 0.5 on its native 1024^3 grid (z = 1, 0 exist), and the pure 2LPT reference at 512^3
# for z = 3, 2, 1, 0.5, 0 (DiffPM cosmology), one task per GPU. investigations/quijote_hr_matched_forward.py truthz / lpt.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
( CUDA_VISIBLE_DEVICES=0 QH_RES=1024 QH_ZEND=3.0 python quijote_hr_matched_forward.py truthz 0 2>&1 | grep -E "truth|Error|Traceback" ) &
( CUDA_VISIBLE_DEVICES=1 QH_RES=1024 QH_ZEND=2.0 python quijote_hr_matched_forward.py truthz 0 2>&1 | grep -E "truth|Error|Traceback" ) &
( CUDA_VISIBLE_DEVICES=2 QH_RES=1024 QH_ZEND=0.5 python quijote_hr_matched_forward.py truthz 0 2>&1 | grep -E "truth|Error|Traceback" ) &
( for z in 3.0 2.0 1.0 0.5 0; do
    if [ $z = 0 ]; then unset QH_ZEND; else export QH_ZEND=$z; fi
    CUDA_VISIBLE_DEVICES=3 QH_RES=512 QH_PHYS=diffpm python quijote_hr_matched_forward.py lpt 0 2>&1 | grep -E "lpt|Error|Traceback"
  done ) &
wait
echo "=== done $(date +%T)"
