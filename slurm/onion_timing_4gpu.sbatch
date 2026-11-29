#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -J onion-timing
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-timing-%j.out
# Warm, IC-free timing of the R = 5 Gpc/h graded lightcone (onion_forward.py ON_LAYOUT=full): one tier per process from the saved
# hand-over states, two passes each (pass 1 is warm), engine section timers on (LH_PROF=1: the tiles' fine IC windows are icw.* / f.icwin).
# Nothing is written to the run directory -> results/onion_timing_full_tier{0..3}.json. 2026-11-24.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for T in 0 1 2 3; do
  ON_LAYOUT=full ON_NDEV=4 ON_TIMING=1 ON_REPS=2 LH_PROF=1 ON_CHECK=0 ON_TIERS=$((T + 1)) ON_START=$T ON_LOAD_STATE=1 \
    ON_ENV0='{"HYPPM_IC_LEVELS": "2"}' python onion_forward.py 2>&1 | grep -E '^\[onion|Traceback|Error|RESOURCE|line [0-9]+, in' | grep -v cuInit
done
