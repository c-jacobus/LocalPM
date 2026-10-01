#!/bin/bash
#SBATCH --job-name=hyppm-setup
#SBATCH -p normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#
# One-off environment setup: venv, JAX CUDA wheels, DISCO-DJ (native build), hyppm (editable).
# Submitted as a batch job rather than run inline in an interactive session, since scipy has to
# compile from source against OpenBLAS (Sherlock's glibc 2.17 predates scipy's manylinux wheel
# floor) and that build must not depend on an OnDemand session staying alive.

set -euo pipefail

ml purge >/dev/null 2>&1 || true
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28
ml load gcc/14.2.0

HYPPM_ROOT=$GROUP_HOME/hyppm
cd "$HYPPM_ROOT"

if [ ! -d venv ]; then
  python3 -m venv venv
fi
source venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

export PIP_CACHE_DIR=$SCRATCH/.pip_cache
export XDG_CACHE_HOME=$SCRATCH/.cache
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

echo "=== installing jax[cuda12] ==="
pip install --upgrade "jax[cuda12]" --extra-index-url https://pypi.nvidia.com/

echo "=== installing DISCO-DJ build deps ==="
pip install pybind11 scikit-build-core einops diffrax h5py numpy scipy matplotlib astropy pytest

echo "=== building/installing DISCO-DJ ==="
pip install --no-build-isolation -e "$HYPPM_ROOT/DISCO-DJ" -v 2>&1 | tail -300

echo "=== installing hyppm (editable) ==="
cat > "$HYPPM_ROOT/pyproject.toml" <<'EOF'
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "hyppm"
version = "0.0.1"
requires-python = ">=3.10"
EOF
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
