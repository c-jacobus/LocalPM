#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J gate-nestxt
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-nested-xtier-%j.out
# 2026-11-21: DIFFPM_DESIGN.md 14.2 with a COARSER outer tier (IC level). Universe: a 2 Gpc/h box. Coarse tier = 256 per Gpc/h (512^3,
# 8 tiles of C = 256); fine noise = the wavelet synthesis of (coarse noise, new details) (1024^3). (1) noise; (2) in parallel: the all-fine
# 512-tier reference on the whole box (64 tiles, IC only) and the coarse tier's own IC run (saves its coarse-grid 2LPT source); (3) the root
# from COARSE-tier inputs only; (4) the 1 Gpc/h inner 512-tier box with the root's fields vs the reference, by distance to its faces.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export HYPPM_PHYSICS=diffpm LH_DEVCACHE=full LH_NDEV=1 LH_TRACER=none LH_LR=lptbc LH_ALLOC=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
N=/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic
G="\[nest\]|\[xt\]|\[ic\] IR|Error|Traceback|RESOURCE|assert"
F="HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025 CH_GHOST=16 GATE_B=16"
CUDA_VISIBLE_DEVICES=0 XT=noise python gate_nested_xtier.py 2>&1 | grep -E "$G" | cut -c1-300
( env $F CUDA_VISIBLE_DEVICES=0 NEST=outer GATE_C=256 LH_NCH=4 LH_NZ=4 NEST_EPS=$N/xt_eps_f_n1024.npy NEST_TAG=_xt python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[ref 512 tier] /' | cut -c1-300 ) &
( CUDA_VISIBLE_DEVICES=1 CH_DX=3.90625 CH_GHOST=8 GATE_B=8 NEST=outer GATE_C=256 LH_NCH=2 LH_NZ=2 NEST_EPS=$N/xt_eps_c_n512.npy NEST_TAG=_xtc NEST_G2=$N/xt_g2c.npy python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[coarse tier] /' | cut -c1-300 ) &
wait
env $F XT=root XT_G2=$N/xt_g2c.npy XT_REF=outer_n1024_xt.npz python gate_nested_xtier.py 2>&1 | grep -E "$G" | cut -c1-400
( env $F CUDA_VISIBLE_DEVICES=0 NEST=inner GATE_C=256 LH_NCH=2 LH_NZ=2 NEST_OUTER=1024_xt HYPPM_IC_IR_EXT=1 NEST_FIELDS=$N/xt_root_n512.npz GATE_TAG=n512_N512_xtier python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[inner, coarse-tier root] /' | cut -c1-1300 ) &
( env $F CUDA_VISIBLE_DEVICES=1 NEST=inner GATE_C=256 LH_NCH=2 LH_NZ=2 NEST_OUTER=1024_xt HYPPM_IC_IR_EXT=1 GATE_TAG=n512_N512_xtier_sametier python gate_nested_ic.py 2>&1 | grep -E "$G" | sed 's/^/[inner, same-tier root] /' | cut -c1-1300 ) &
wait
echo "=== $(date +%T) done"
