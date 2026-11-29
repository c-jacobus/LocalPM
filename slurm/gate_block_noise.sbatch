#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J gate-bnoise
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/gate-block-noise-%j.out
# Block-owned noise gates (DIFFPM_DESIGN.md 21.1): the noise itself, then the C = 256 tile forward + gradient fed BlockNoise vs the same noise
# as an array. 2026-11-27.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
python gate_block_noise.py 2>&1 | grep -E 'verdict|maxabs|identical|t_window'
CUDA_VISIBLE_DEVICES=0 LH_ALLOC=platform BENCH_C=256 BENCH_B=16 LH_TRACER=none LH_NCH=1 LH_NZ=1 LH_NDEV=1 LH_DEVCACHE=full CH_GHOST=16 LH_OBSZ=0.5 \
  python gate_block_noise_engine.py 2>&1 | grep -E '^\{|Traceback|Error|line [0-9]+'
