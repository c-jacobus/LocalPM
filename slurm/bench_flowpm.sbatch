#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -J flowpm-bench
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/flowpm-bench-%j.out
# 2026-11-09: FlowPM on the matched-IC benchmark (investigations/bench_flowpm_matched_ic.py), one arm per job (debug queue, timing).
# usage: sbatch slurm/bench_flowpm.sbatch NSTEP [PM_FACTOR]; then the JAX env's `bench_codes_matched_ic.py pos` imports the positions.
cd /global/u1/c/cjacobus/LocalPM/investigations
module load tensorflow/2.15.0
export PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site_flowpm TF_CPP_MIN_LOG_LEVEL=2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python bench_flowpm_matched_ic.py "$@" 2>&1 | grep -v "casting an input of type complex64"
T=flowpm_m${2:-1}_n$1; O=/global/cfs/cdirs/nyx/cjacobus_bench_codes
if [ -f $O/pos_$T.npy ]; then
  module unload tensorflow/2.15.0
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform PYTHONPATH=
  python bench_codes_matched_ic.py pos $T $O/pos_$T.npy $O/metain_$T.json 2>&1 | tail -3
fi
