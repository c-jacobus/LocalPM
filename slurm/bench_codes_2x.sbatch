#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J codes-2x
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-codes-2x-%j.out
# 2026-11-18 (user: "Run a similar plot for a 2x mesh and on 256 2x"): the GPU codes at the 2x force mesh on the Quijote fiducial #0 matched
# field -- 512^3 particles (1024^3 mesh) and 256^3 particles (512^3 mesh, the shared field exactly truncated) -- one code per GPU.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
H="QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_PHYS=diffpm QH_LPORD=2 QH_LRSRC=convf QH_NDEV=1 QH_MF=2 QH_NP=16"
( export CUDA_VISIBLE_DEVICES=0
  env $H QH_RES=512 QH_C=256 QH_G=16 python quijote_hr_matched_forward.py run fid512 16 2>&1 | grep -E "evolved|dynamics total|Error|Traceback" | sed 's/^/[ours512] /'
  env $H QH_RES=256 QH_C=128 QH_G=8 python quijote_hr_matched_forward.py run fid256 8 2>&1 | grep -E "evolved|dynamics total|Error|Traceback" | sed 's/^/[ours256] /' ) &
( export CUDA_VISIBLE_DEVICES=1
  DJ_SAVE_DELTA=1 python bench_discodj_matched.py 2 16 2>&1 | grep -E "djbench|Error|Traceback" | sed 's/^/[dj512] /'
  BENCH_RES=256 python bench_discodj_matched.py 2 16 2>&1 | grep -E "djbench|Error|Traceback" | sed 's/^/[dj256] /' ) &
( export CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2
  python bench_codes_matched_ic.py jaxpm 64 2 2>&1 | grep -E "t_forward|Error|Traceback|RESOURCE" | cut -c1-300 | sed 's/^/[jaxpm512] /'
  BENCH_RES=256 python bench_codes_matched_ic.py jaxpm 64 2 2>&1 | grep -E "t_forward|Error|Traceback|RESOURCE" | cut -c1-300 | sed 's/^/[jaxpm256] /' ) &
( export CUDA_VISIBLE_DEVICES=3
  BENCH_RES=256 python bench_codes_matched_ic.py pmwd 2 16 0 2>&1 | grep -E "t_forward|Error|Traceback|RESOURCE" | cut -c1-300 | sed 's/^/[pmwd256] /' ) &
wait
echo "=== done $(date +%T)"
