#!/bin/bash
module --force purge >/dev/null 2>&1
ml devel python/3.12.1 >/dev/null 2>&1
ml system gcc/14.2.0 >/dev/null 2>&1
ml math openblas/0.3.28 gsl/2.8 >/dev/null 2>&1
unset PYTHONPATH
source /home/groups/ophilcox/hyppm/venv/bin/activate
cd /home/users/jacobus/LocalPM/investigations
export XLA_PYTHON_CLIENT_PREALLOCATE=false

set -e
for ix in 0 1; do
  for iy in 0 1; do
    for iz in 0 1; do
      echo "=== octant ($ix,$iy,$iz) tiled ==="
      python3 multichunk_grad_tiled_one.py "$ix" "$iy" "$iz"
      echo "=== octant ($ix,$iy,$iz) mono ==="
      python3 multichunk_grad_mono_one.py "$ix" "$iy" "$iz"
    done
  done
done
echo "=== aggregating ==="
python3 multichunk_grad_aggregate.py
echo "=== ALL DONE ==="
