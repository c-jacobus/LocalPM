#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 01:00:00 -J hyppm-bench-4chunk-host
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-4chunk-host-%j.out
# 2026-10-20: 2 x 2 x 1 Gpc/h, 4 chunks of C = 512 (+32), one per GPU, FFT-free ICs, HEFT combined, TSC: forward AND gradient,
# the global fine fields on the host (LH_HOST=1, default) vs on GPU 0 (LH_HOST=0), with the section profile.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
for host in ${BENCH_HOSTS:-1}; do for extra in ${BENCH_EXTRAS:-LH_IC_MEMPROBE=1 LH_IC_PSIPARK=1}; do
  log=/global/u1/c/cjacobus/LocalPM/results/bench-4chunk-host-${SLURM_JOB_ID}-host${host}-${extra//=/_}.log
  echo "=== $(date +%T) LH_HOST=$host  (full log $log)"
  env LH_HOST=$host LH_IC=fftfree LH_PROF=1 LH_TRACER=heft LH_HEFT_MODE=combined CH_PM_ORDER=3 LH_NCH=2 LH_NZ=1 LH_NDEV=4 \
      BENCH_C=512 BENCH_B=32 BENCH_TAG=_4ch_fftfree_combined_host${host}_${extra//=/_}_fg $extra /usr/bin/time -v python bench_lc_chunk512_full.py > $log 2>&1
  grep -E "^rep|memprobe|\[checksum\]|\[sections\]|\[alloc\]|device-resident|RESOURCE|Error|Maximum resident" $log
  grep -q "^rep 2" $log || { echo "--- traceback tail:"; grep -v "^E1020" $log | tail -30; }
done; done
