#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:25:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J gate-bandwin
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-band-window-%j.out
# 2026-11-20: DIFFPM_DESIGN.md section 14 step 1b's design number -- the production coarse BAND operator (IR level on) per tile on a window
# with margin M vs once on the whole periodic coarse box (tests/diffpm/band_window_check.py). GPU 0: float64, 2 Gpc/h box, 1 Gpc/h tiles
# (accuracy); GPU 1: float32, same (time and float32 accuracy); GPU 2: float64, 0.5 Gpc/h tiles (C = 256-class tiles).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false HYPPM_PHYSICS=diffpm HYPPM_IC_IR=1
cd /global/u1/c/cjacobus/LocalPM
G="bandwin|icir\] IR|\[ic\] IR|Error|Traceback|RESOURCE"
# third round (2026-11-21): the order-2 split at k_s = 0.025 (the IR share further from its lattice's Nyquist) -- band window + IC gate.
export HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025
( CUDA_VISIBLE_DEVICES=0 JAX_ENABLE_X64=0 BW_M=32,48 BW_TAG=n512_N256_C128_ir2_ks0250 python tests/diffpm/band_window_check.py 2>&1 | grep -E "$G" | sed 's/^/[ks025 C128] /' | cut -c1-420 ) &
( CUDA_VISIBLE_DEVICES=1 JAX_ENABLE_X64=0 BW_C=64 BW_M=32,48 BW_TAG=n512_N256_C64_ir2_ks0250 python tests/diffpm/band_window_check.py 2>&1 | grep -E "$G" | sed 's/^/[ks025 C64] /' | cut -c1-420 ) &
( cd investigations; CUDA_VISIBLE_DEVICES=2 LH_DEVCACHE=full LH_NCH=2 LH_NZ=2 LH_NDEV=1 LH_TRACER=none LH_LR=lptbc LH_ALLOC=platform CH_GHOST=16 GATE_C=256 GATE_B=16 GATE_TAG=n512_c256_ir2_ks0250 python gate_ic_ir.py 2>&1 | grep -E "$G|icir\]" | sed 's/^/[ks025 gate] /' | cut -c1-330 ) &
wait
echo "=== $(date +%T) done"
