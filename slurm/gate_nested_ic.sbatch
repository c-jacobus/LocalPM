#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J gate-nestic
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-nested-ic-%j.out
# 2026-11-21: DIFFPM_DESIGN.md 14.2's first gate (IC stage): a 0.5 Gpc/h inner box (256^3, 8 tiles of C = 128) inside a 1 Gpc/h outer
# periodic box (512^3, 8 tiles of C = 256), 512 tier, order-2 IR split at k_s = 0.025. Inner box with the OUTER box's IR fields, and with
# its own internal IR level for comparison; error against the outer box by distance to the inner box's faces.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export HYPPM_PHYSICS=diffpm HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025 LH_DEVCACHE=full LH_NCH=2 LH_NZ=2 LH_NDEV=1 LH_TRACER=none LH_LR=lptbc LH_ALLOC=platform CH_GHOST=16 GATE_B=16
cd /global/u1/c/cjacobus/LocalPM/investigations
G="\[nest\]|\[ic\] IR|Error|Traceback|RESOURCE|assert"
# round four (2026-11-21): psi_2's coarse Poisson level with the IR split (fits rebuilt). (a) the 0.5 Gpc/h-box check that the split
# does not change the outer box's own fields: outer 512^3 with NO IR level vs with the order-2 split (rel rms of delta, psi_1, psi_2);
# (b) the 1-in-2 Gpc/h nesting pair again, psi_2 included, external fields tapered.
( export CUDA_VISIBLE_DEVICES=0
  HYPPM_IC_IR=0 NEST=outer GATE_C=256 NEST_TAG=_ir0 python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[512 ir0] /' | cut -c1-300
  NEST=outer GATE_C=256 NEST_CMP=outer_n512_ir0.npz python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[512 ir2] /' | cut -c1-300 ) &
( export CUDA_VISIBLE_DEVICES=1
  NEST=outer GATE_C=256 LH_NCH=4 LH_NZ=4 python gate_nested_ic.py 2>&1 | grep -E "$G" | cut -c1-300
  NEST=inner GATE_C=256 NEST_OUTER=1024 HYPPM_IC_IR_EXT=1 GATE_TAG=n512_N512_ext_c2split python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[1in2 ext] /' | cut -c1-1300 ) &
wait
echo "=== $(date +%T) done"
