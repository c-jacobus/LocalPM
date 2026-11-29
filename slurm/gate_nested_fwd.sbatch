#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J gate-nestfwd
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-nested-fwd-%j.out
# 2026-11-21: DIFFPM_DESIGN.md 14.2 -- the nesting gate through the full forward (DM only, lightcone matter): a 0.5 Gpc/h inner box
# (8 tiles of C = 128) with the OUTER IR fields / with its own IR level, vs the 1 Gpc/h outer periodic box (8 tiles of C = 256), 512 tier.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export HYPPM_PHYSICS=diffpm HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025 LH_NCH=2 LH_NZ=2 LH_NDEV=1 LH_TRACER=none LH_LR=lptbc LH_ALLOC=platform CH_GHOST=16 GATE_B=16
cd /global/u1/c/cjacobus/LocalPM/investigations
G="\[nestf\]|\[ic\] IR|Error|Traceback|RESOURCE|assert"
# round three (2026-11-21): psi_2's coarse Poisson level with the IR split, its long band from the OUTER box too (tapered like the others).
( CUDA_VISIBLE_DEVICES=0 NEST=outer GATE_C=256 python gate_nested_fwd.py 2>&1 | grep -E "$G" | cut -c1-300
  CUDA_VISIBLE_DEVICES=0 NEST=inner GATE_C=128 HYPPM_IC_IR_EXT=1 GATE_TAG=n512_N256_ext_c2split python gate_nested_fwd.py 2>&1 | grep -E "$G" | sed 's/^/[0.5in1 ext] /' | cut -c1-1000 ) &
( CUDA_VISIBLE_DEVICES=2 NEST=outer GATE_C=256 LH_NCH=4 LH_NZ=4 python gate_nested_fwd.py 2>&1 | grep -E "$G" | cut -c1-300
  CUDA_VISIBLE_DEVICES=2 NEST=inner GATE_C=256 NEST_OUTER=1024 HYPPM_IC_IR_EXT=1 GATE_TAG=n512_N512_ext_c2split python gate_nested_fwd.py 2>&1 | grep -E "$G" | sed 's/^/[1in2 ext] /' | cut -c1-1400 ) &
wait
echo "=== $(date +%T) done"
