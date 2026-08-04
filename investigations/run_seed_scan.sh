#!/bin/bash
module --force purge >/dev/null 2>&1
ml devel python/3.12.1 >/dev/null 2>&1
ml system gcc/14.2.0 >/dev/null 2>&1
ml math openblas/0.3.28 gsl/2.8 >/dev/null 2>&1
unset PYTHONPATH
source /home/groups/ophilcox/hyppm/venv/bin/activate
cd /home/users/jacobus/LocalPM/investigations
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec python3 multi_chunk_seed_scan.py "$1"
