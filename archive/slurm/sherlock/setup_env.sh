#!/bin/bash
# One-off environment setup, run directly in an interactive session (not sbatch --
# this project's OnDemand dashboard session rotates nodes every 20-120 min, which
# kills backgrounded builds; run this in the foreground of a session you intend to
# keep watching, or via `sbatch slurm/setup_env.sbatch` if using a real batch allocation).
#
# venv + DISCO-DJ (heavy) live in $GROUP_HOME/hyppm; hyppm itself is installed
# editable from $HOME/LocalPM (this repo).
set -euo pipefail

ml purge >/dev/null 2>&1 || true
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28
ml load gcc/14.2.0

VENV_ROOT=$GROUP_HOME/hyppm
HYPPM_ROOT=$HOME/LocalPM
mkdir -p "$VENV_ROOT"

if [ ! -d "$VENV_ROOT/venv" ]; then
  python3 -m venv "$VENV_ROOT/venv"
fi
source "$VENV_ROOT/venv/bin/activate"
python -m pip install --upgrade pip wheel setuptools

export PIP_CACHE_DIR=$SCRATCH/.pip_cache
export XDG_CACHE_HOME=$SCRATCH/.cache
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

echo "=== installing jax[cuda12] ==="
# Pinned to 0.5.3: jax-cuda12-plugin>=0.6.0 requires nvidia-cudnn-cu12>=9.8, which only ships
# manylinux_2_27+ wheels (glibc>=2.27). Sherlock's compute nodes are glibc 2.17 (RHEL7-based).
# <=0.5.3 accepts cudnn>=9.1, which still has a manylinux2014 (glibc 2.17) wheel at 9.5.0.50.
# diffrax requires jax>=0.4.38, so 0.5.3 satisfies that too.
pip install "jax[cuda12]==0.5.3" --extra-index-url https://pypi.nvidia.com/

echo "=== installing DISCO-DJ build deps ==="
pip install pybind11 scikit-build-core einops diffrax h5py numpy scipy matplotlib astropy pytest

echo "=== building/installing DISCO-DJ ==="
pip install --no-build-isolation -e "$VENV_ROOT/DISCO-DJ" -v 2>&1 | tail -300

echo "=== installing hyppm (editable, from LocalPM) ==="
pip install --no-build-isolation -e "$HYPPM_ROOT"

echo "=== verifying imports ==="
python -c "
import jax
print('jax devices:', jax.devices())
import discodj
print('discodj OK:', discodj.__file__)
import discodj_native
print('discodj_native OK:', discodj_native.__file__)
import hyppm
print('hyppm OK:', hyppm.__file__)
"
echo "=== SETUP DONE ==="
