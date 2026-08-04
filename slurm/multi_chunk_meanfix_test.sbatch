#!/bin/bash
#SBATCH --job-name=hyppm-meanfix-test
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MEM:80GB
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/users/jacobus/hyppm_logs/meanfix_test-%j.out
#
# Compares the multi-chunk tiling assembly (original + a candidate local-mean-subtraction fix)
# against BOTH the monolithic run_no_split reference AND DISCO-DJ's true spectral reference, at
# res_super=512 -- see multi_chunk_meanfix_test.py's own docstring for the full rationale.
# Reuses cached IC/monolithic/original-chunk results from the twenty-second session; only the
# true-DISCO-DJ reference (CPU) and the 8 fixed-chunk runs (GPU) are new work.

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

cd "$HOME/LocalPM/investigations"

echo "=== nvidia-smi at job start ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

echo "=== meanfix test, res=512 ==="
python3 -u multi_chunk_meanfix_test.py 512

echo "=== DONE ==="
