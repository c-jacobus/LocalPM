#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J amr-emul
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/amr-emulation-%j.out
# 2026-11-10 (user: "Try running end to end for real, using predefined mask, test P(k) r(k) vs 1x and 2x, also try the AMR mask allowing up to
# 4x res"): matched-IC fields on Quijote fid512, 8 open C = 256 + 24 tiles (G = 8), convf, 12 steps from 2LPT at a = 0.1, no PGD. References: full
# 1x / 2x / 4x short-range meshes (plain multilevel, no pyramid); AMR emulation arms (QH_AMR, see quijote_hr_matched_forward.py).
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
BASE="QH_RES=512 QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_C=256 QH_NDEV=1 QH_LPORD=2 QH_LRSRC=convf QH_AINI=0.1 QH_NP=12"
O=/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/amr_logs
arm() {  # GPU name extra-env...
  local G=$1 N=$2; shift 2
  env $BASE "$@" CUDA_VISIBLE_DEVICES=$G python quijote_hr_matched_forward.py run fid512 > $O/$N.run.log 2>&1 || echo "FAILED run $N"
  env $BASE "$@" JAX_PLATFORMS=cpu python quijote_hr_matched_forward.py compare fid512 > $O/$N.cmp.log 2>&1 || echo "FAILED compare $N"
  echo "done $N $(date +%H:%M)"; }
( arm 0 mf1 QH_MF=1;               arm 0 amr10 QH_AMR=0.10;          arm 0 amr05 QH_AMR=0.05 ) &
( arm 1 mf4 QH_MF=4;               arm 1 amr10live QH_AMR=0.10 QH_AMR_LIVE=1 ) &
( arm 2 mf2 QH_MF=2;               arm 2 amr15 QH_AMR=0.15;          arm 2 amr20 QH_AMR=0.20 ) &
( arm 3 amr10n05 QH_AMR=0.10:0.05; arm 3 amr10d4 QH_AMR=0.10 QH_AMR_DIRECT=1 ) &
wait
