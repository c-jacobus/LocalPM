#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 00:15:00 -J hyppm-bench-xfer
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/bench-xfer-%j.out
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
XLA_PYTHON_CLIENT_PREALLOCATE=false python bench_xfer_methods.py 2>&1 | grep -v "^E1020"
