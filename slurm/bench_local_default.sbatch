#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 01:00:00 -J hyppm-bench-local
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-local-default-%j.out
# 2026-10-22: the LOCAL default at the production layout -- BGS_ANY 2 x 2 x 1 Gpc/h = 4 x 4 x 2 chunks of C = 256 + 24 on one
# node (LH_NDEV=4, 8 groups), open tile CH_GHOST=8, LH_LR=lptbc (margin 12, 2+2 cycles), CIC, HEFT with held coefficients
# (combined), lite device mode + recompute (the launcher's settings): forward + gradient with the section profile.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
export LH_NP=12 LH_NCH=4 LH_NZ=2 LH_NDEV=4 LH_RECOMPUTE=1 LH_IC=fftfree LH_LR=lptbc LH_DEVCACHE=${LH_DEVCACHE:-lite} CH_GHOST=8
export LH_TRACER=heft LH_HEFT_MODE=channels LH_HEFT_C0=1,0.3,0,0,0 LH_HEFT_FS=0.25 LH_HEFT_SIG=4.0
export LH_HEFT_ORTHO=/global/u1/c/cjacobus/LocalPM/results/heft_meansub_constants_abacus.json
for extra in ${BENCH_EXTRAS:-LH_PROF=1}; do
  log=/global/u1/c/cjacobus/LocalPM/results/bench-local-default-${SLURM_JOB_ID}-${extra//=/_}.log
  echo "=== $(date +%T) $extra  (full log $log)"
  env LH_PROF=1 $extra BENCH_C=256 BENCH_B=24 BENCH_COMBINE=${BENCH_COMBINE:-1} BENCH_TAG=_local_${extra//=/_} \
      /usr/bin/time -v python bench_lc_chunk512_full.py > $log 2>&1
  grep -E "^rep|^\[ic\]|^\[build\]|\[checksum\]|\[sections\]|RESOURCE|Error|Maximum resident" $log | grep -v "^E10"
done
