#!/bin/bash
# 2026-10-15 round 2: push the late 2LPT start (a = 0.1-0.3, 4-8 steps) and the propagation test against an LPT-like
# baseline (the same mosaic with ONE BullFrog step, LH_NP=1) instead of the delta_L kernel.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_NDEV=1 LH_IC=fftfree LH_TRACER=heft LH_DEVCACHE=lite BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes
O=/pscratch/sd/c/cjacobus/hyppm_runs/lpt_experiments
for cfg in 0.1:6 0.1:5 0.1:4 0.15:8 0.15:6 0.2:8 0.2:6 0.2:4 0.3:6 0.3:4; do
  IFS=: read a n <<< "$cfg"; echo "=== start a=$a n=$n $(date +%T)"
  LH_NP=16 BENCH_AINI=$a BENCH_NP=$n BENCH_2LPT0=1 python bench_codes_matched_ic.py ours > $O/start2_a${a}_n${n}.log 2>&1; echo "    exit $?"
done
for np in 1 16; do
  echo "=== propagation LH_NP=$np $(date +%T)"
  LH_NP=$np LH_NCH=1 LH_NZ=1 LH_LR=global python lpt_propagation_test.py > $O/prop_np$np.log 2>&1; echo "    exit $?"
  cp /global/u1/c/cjacobus/LocalPM/results/lpt_propagation_test.json /global/u1/c/cjacobus/LocalPM/results/lpt_propagation_test_np$np.json
  grep "^beyond" $O/prop_np$np.log
done
echo "=== scoring $(date +%T)"
JAX_PLATFORMS=cpu python bench_codes_matched_ic.py compare 2>&1 | grep "ours_cic_a\|ours_cic_n16 " | cut -c1-260
echo "=== done $(date +%T)"
