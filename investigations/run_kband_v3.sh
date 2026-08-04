#!/bin/bash
module --force purge >/dev/null 2>&1
ml devel python/3.12.1 >/dev/null 2>&1
ml system gcc/14.2.0 >/dev/null 2>&1
ml math openblas/0.3.28 gsl/2.8 >/dev/null 2>&1
unset PYTHONPATH
source /home/groups/ophilcox/hyppm/venv/bin/activate
cd /home/users/jacobus/LocalPM/investigations

set -e
echo "=== reference ==="
python3 kband_make_reference.py
for b in 50.0 75.0 100.0 200.0 400.0; do
  echo "=== b=$b ==="
  python3 kband_run_one_b.py "$b"
done
echo "=== ALL DONE ==="
