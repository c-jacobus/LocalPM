#!/bin/bash
#SBATCH --job-name=hyppm-gate
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=%x-%j.out
#
# Submit one gate (or all gates, in order, stopping at the first failure):
#   sbatch slurm/gate.sbatch                     # all gates, in order (A -> E)
#   sbatch slurm/gate.sbatch test_b_ksplit.py     # a single gate
#
# Verify partition/GPU availability before relying on this (`sh_part`, `node_feat`) --
# module names and partitions drift; do not trust this file blindly (DESIGN.md sec 2).

set -euo pipefail

ml purge >/dev/null 2>&1 || true
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28
ml load gcc/14.2.0

VENV_ROOT=$GROUP_HOME/hyppm    # heavy deps (venv, DISCO-DJ clone) live here
HYPPM_ROOT=$HOME/LocalPM       # source (hyppm package, tests, this script) lives here
source "$VENV_ROOT/venv/bin/activate"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export HYPPM_OUT=$SCRATCH/hyppm_runs
mkdir -p "$HYPPM_OUT"

python -c "import jax; print('jax devices:', jax.devices())"

cd "$HYPPM_ROOT"
if [ "$#" -eq 0 ]; then
  pytest -x -v tests/
else
  pytest -x -v "tests/$1"
fi
