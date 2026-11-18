#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q debug -N 1 --gpus-per-node 4 -t 00:30:00 -J pyr-fid512
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/pyr-fid512-c512-%j.out
# 2026-11-04: the code-audit row for the NEW mosaic default (2x mesh, pyramid force): Quijote fid #0 (fid512), one C = 512 + 24 open
# chunk, G = 8, CIC source (LH_LP_ORDER 2 under convf/pyr), the mosaic's pinned dynamics (12 BullFrog steps from 2LPT at a = 0.1)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
E="QH_RES=512 QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_C=512 QH_NDEV=1 QH_LPORD=2 QH_LRSRC=convf QH_MF=2 QH_PYR=1.2 QH_NP=12 QH_AINI=0.1"
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched
env $E QH_TIMEREP=1 python quijote_hr_matched_forward.py run fid512 > $O/run_fid512_pyr_c512_np12.log 2>&1 || { echo FAILED; grep -v WARN $O/run_fid512_pyr_c512_np12.log | tail -5; exit 1; }
grep -E "PYRAMID|TIMEREP|dynamics total" $O/run_fid512_pyr_c512_np12.log
env $E JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare fid512 > $O/compare_fid512_pyr_c512_np12.log 2>&1
grep -E "^  k " $O/compare_fid512_pyr_c512_np12.log
