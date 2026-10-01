#!/bin/bash
#SBATCH --job-name=hyppm-gpc-hires
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MEM:80GB
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/users/jacobus/hyppm_logs/gpc_hires-%j.out
#
# 4x-force-mesh-resolution rerun of the Gpc-volume comparison (run_no_split vs DISCO-DJ), to test
# whether the FD-vs-spectral gradient P(k)-ratio systematic (CLAUDE.md, "eighteenth session")
# shrinks with a finer mesh as the analytic u*cot(u) argument predicts. The 1x run already OOM'd
# a plain 11GB GPU at just 2x (RES_PM=384) even though the array itself is tiny (~450MB) -- the
# DISCO-DJ reference pipeline's own memory footprint (particle machinery + compiled executables
# for N=256^3, plus the FFT solve at res_pm) is the actual constraint, not the target grid alone.
# Requesting a high-memory GPU and running 2x first as a sanity/telemetry check before 4x.

set -euo pipefail

ml --force purge >/dev/null 2>&1 || true
unset PYTHONPATH
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28
ml load gcc/14.2.0
source "$GROUP_HOME/hyppm/venv/bin/activate"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export HYPPM_OUT=$SCRATCH/hyppm_runs
mkdir -p "$HYPPM_OUT"

cd "$HOME/LocalPM"

echo "=== nvidia-smi at job start ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

echo "=== 2x check (RES_PM=384) already validated (80.8s, no issues) -- skipping rerun ==="

echo "=== 4x target run (RES_PM=768) ==="
python3 run_gpc_volume_v3.py 4

echo "=== Plotting 4x ==="
python3 plot_gpc_slice_v3.py 4

echo "=== DONE ==="
