#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J zs-lpc
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/zs-lpc-%j.out
# Gate run of LH_LP_COARSE (investigations/gate_lp_coarse.py): zoom_suite.py ours ZS_ARM=uni512 with ZS_ENV / ZS_TAG from --export. 2026-11-26.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
ZS_ARM=uni512 python zoom_suite.py ours 2>&1 | grep -E 'warm forward|Traceback|Error'
