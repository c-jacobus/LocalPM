# source this to get a working hyppm/DISCO-DJ environment (interactive use)
# usage: source slurm/activate.sh
module --force purge >/dev/null 2>&1 || true   # plain `ml purge` leaves py-jupyterlab/python-3.9
unset PYTHONPATH                               # (a Sherlock site default) loaded, which pins a
                                                # python3.9 site-packages dir into PYTHONPATH and
                                                # breaks the venv's python3.12 numpy/scipy import
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28   # scipy dynamically links libopenblas.so.0 at IMPORT time too, not just build time
ml load gcc/14.2.0
source $GROUP_HOME/hyppm/venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export HYPPM_OUT=$SCRATCH/hyppm_runs
mkdir -p "$HYPPM_OUT"
