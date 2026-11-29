#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:25:00
#SBATCH -J box512-def
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-box512-defaults-%j.out
# The code-comparison box panel's "Ours" record re-measured with the 2026-11-28 defaults (LH_CT_GPU, resident layout; long range as is:
# fine source), same configuration as bench_lc_chunk512_full_diffpm_n512_c512_mf1_none_bfc_noic.json; two replicas on two GPUs.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
hostname; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
for i in 0 1; do
  ( CUDA_VISIBLE_DEVICES=$i BENCH_C=512 BENCH_B=16 BENCH_NOIC=1 LH_ALLOC=bfc LH_TRACER=none LH_NCH=1 LH_NZ=1 LH_NDEV=1 LH_DEVCACHE=full \
      BENCH_TAG=_diffpm_n512_c512_mf1_none_bfc_noic_1128r$i python bench_lc_chunk512_full.py 2>&1 | grep -E 'memory layout|rep [0-2]|RESOURCE|Traceback' | sed "s/^/[r$i] /" ) &
done
wait
