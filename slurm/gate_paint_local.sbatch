#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J gate-paintlocal
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-paint-local-%j.out
# 2026-11-20: step 3 of DIFFPM_DESIGN.md section 14 -- LH_PAINT_LOCAL=1 (a tile paints all its particles and keeps its core cells) against
# the core-owned painting + fold, 2 x 2 x 2 tiles of C = 128, HEFT, full forward + gradient (gate_lc_speed_equivalence.py save / compare).
# One arm per GPU: 512 tier B = 16; 512 tier B = 24; 256 tier B = 8; and the hyperion-vs-LagrangianCA full-model check.
set -u
H=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin/python
L=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false HYPPM_PHYSICS=diffpm LH_TRACER=heft LH_NDEV=1 LH_LR=lptbc
cd /global/u1/c/cjacobus/LocalPM/investigations
F="^g:|^m:|^ge:|^forward|^rep 2|saved|Error|Traceback|RESOURCE|Killed|directional|galaxy mean"
arm() {  # gpu tag env...
  local gpu=$1 tag=$2; shift 2
  ( export CUDA_VISIBLE_DEVICES=$gpu LH_NCH=2 LH_NZ=2 GATE_C=128 "$@"
    LH_PAINT_LOCAL=0 $H gate_lc_speed_equivalence.py save paintlocal_$tag 2>&1 | grep -E "$F" | sed "s/^/[$tag fold] /" | cut -c1-220
    LH_PAINT_LOCAL=1 $H gate_lc_speed_equivalence.py compare paintlocal_$tag 2>&1 | grep -E "$F" | sed "s/^/[$tag local] /" | cut -c1-220 ) &
}
# second round (2026-11-20): SNAPSHOT=1 (flat sky, parallel LOS). The lightcone geometry of the first round put an observer inside a periodic
# box: buffer particles across a WRAP seam see the observer from the other image (flipped LOS), which is the gate's artifact, not painting's.
export SNAPSHOT=1
# third round: the 256 tier's buffer / ghost widths (B = 8, G = 8 failed the power target in round two)
arm 0 snap_n256_b12 CH_DX=3.90625 CH_GHOST=8 GATE_B=12
arm 1 snap_n256_b16 CH_DX=3.90625 CH_GHOST=8 GATE_B=16
arm 2 snap_n256_b8_g16 CH_DX=3.90625 CH_GHOST=16 GATE_B=8
arm 3 snap_n256_b16_g16 CH_DX=3.90625 CH_GHOST=16 GATE_B=16
wait
echo "=== $(date +%T) done"
