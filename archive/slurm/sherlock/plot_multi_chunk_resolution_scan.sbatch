#!/bin/bash
#SBATCH --job-name=hyppm-plot-multichunk-res
#SBATCH -p normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/users/jacobus/hyppm_logs/plot_multichunk_res-%j.out
#
# Pure post-processing (load cached arrays, FFT-based r(k)/P(k), matplotlib) -- no GPU needed.
# The interactive dashboard node's ~8GB host-RAM allocation (mem=7958M, same constraint hit
# throughout the twenty-second session) SIGKILL'd this at the 512 case (loading 9 arrays +
# FFT workspace at 512^3 exceeds it); a normal-partition CPU job with real memory fixes it.

set -euo pipefail

ml --force purge >/dev/null 2>&1 || true
unset PYTHONPATH
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28
ml load gcc/14.2.0
source "$GROUP_HOME/hyppm/venv/bin/activate"

export JAX_ENABLE_X64=1
export JAX_PLATFORMS=cpu
export HYPPM_OUT=$SCRATCH/hyppm_runs
mkdir -p "$HYPPM_OUT"

cd "$HOME/LocalPM/investigations"
python3 -u plot_multi_chunk_resolution_scan.py

echo "=== DONE ==="
