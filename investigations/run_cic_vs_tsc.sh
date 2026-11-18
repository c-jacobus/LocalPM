#!/bin/bash
# CIC vs TSC against Quijote at 512^3 (quijote_cic_vs_tsc.py), with the 2026-10-08 /pscratch OST-61 workarounds:
#  - numpy / scipy / jax / filelock from a verified-wheel overlay on the home filesystem (their env copies have files on OST 61)
#  - bytecode redirected off the env's __pycache__ dirs (PYTHONPYCACHEPREFIX)
#  - no GPU preallocation (a hung process must not lock the GPU); the JAX compile cache is disabled inside the script
#  - nothing that imports matplotlib / zarr / pytest plugins (files on OST 61)
set -u
cd /global/u1/c/cjacobus/hyppm_dev4/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export PYTHONPYCACHEPREFIX=/global/u1/c/cjacobus/ost61_overlay/pycache
export PYTHONPATH=/global/u1/c/cjacobus/hyppm_dev4:/global/u1/c/cjacobus/ost61_overlay/site
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform LH_NP=16
LOG=/global/u1/c/cjacobus/cic_vs_tsc_logs; mkdir -p $LOG
for step in "run 3" "run 2" "time 3" "time 2" "compare"; do
  tag=$(echo $step | tr ' ' '_')
  echo "=== $step $(date +%T)"
  timeout 3000 python quijote_cic_vs_tsc.py $step > $LOG/$tag.log 2>&1; echo "    exit $?"
  grep -v -i "warn\|^W10\|rematerial" $LOG/$tag.log | tail -8
done
