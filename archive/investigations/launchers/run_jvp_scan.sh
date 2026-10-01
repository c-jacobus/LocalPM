#!/bin/bash
module --force purge >/dev/null 2>&1
ml devel python/3.12.1 >/dev/null 2>&1
ml system gcc/14.2.0 >/dev/null 2>&1
ml math openblas/0.3.28 gsl/2.8 >/dev/null 2>&1
unset PYTHONPATH
source /home/groups/ophilcox/hyppm/venv/bin/activate
cd /home/users/jacobus/LocalPM/investigations

set -e
for eps in 0.01 0.002; do
  echo "=== eps=$eps ==="
  python3 jvp_exterior_test.py "$eps"
done
echo "=== ALL DONE ==="
