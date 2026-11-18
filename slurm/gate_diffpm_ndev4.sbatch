#!/bin/bash
#SBATCH --job-name=diffpm-ndev4
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/gate-diffpm-ndev4-%j.out
# 2026-11-18: the multi-GPU paths after the DiffPM refactors of 2026-11-16 / 17 (settings layer, split engine, three-level IC, new ghost
# defaults): the 2 x 2 x 1 mosaic on a GROUP OF 4 GPUs (pmap over devices, the per-device IC coarse split with the BAO level) against the
# references saved on ONE device before the refactors (gate_lc_speed_equivalence.py, speed_gate/set_*_ref.npz). WHICH=heft512|heft256|mf2
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
G="LH_NDEV=4 LH_DEVCACHE=full LH_LR=lptbc CH_A_INI=0.1 LH_NP=8 LH_NCH=2 LH_NZ=1"
case ${WHICH:-heft512} in
  heft512) env $G LH_TRACER=heft CH_GHOST=8 GATE_C=128 GATE_B=16 python gate_lc_speed_equivalence.py compare set_n512_heft set_n512_heft_ndev4 ;;
  heft256) env $G LH_TRACER=heft CH_DX=3.90625 CH_GHOST=4 GATE_C=128 GATE_B=8 LH_FOG_D0=10 LH_FOG_ALPHA=2.2 python gate_lc_speed_equivalence.py compare set_n256_heft set_n256_heft_ndev4 ;;
  mf2)     env $G LH_TRACER=none LH_MF=2 LH_NP=16 CH_GHOST=8 GATE_C=128 GATE_B=16 python gate_lc_speed_equivalence.py compare set_n512_mf2 set_n512_mf2_ndev4 ;;
esac
echo "=== exit $? $(date) ==="
