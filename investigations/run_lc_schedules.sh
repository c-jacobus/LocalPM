#!/bin/bash
# 2026-10-15: late-dense BullFrog schedules (CH_SCHED=lc:k1:k2:a_c) at the late 2LPT start (a = 0.1).
#  lightcone: 2 x 2 x 2 mosaic of C = 256, lptbc, B = 24, vs the converged 24-step uniform reference (speed_gate/lc24_ref.npz)
#  snapshot:  single 512^3 box vs Quijote (bench_codes_matched_ic.py ours)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_NDEV=1 LH_IC=fftfree LH_TRACER=heft LH_DEVCACHE=lite LH_NCH=2 LH_NZ=2 GATE_C=256 CH_A_INI=0.1 LH_LR=lptbc GATE_B=24 LH_IC_E1=60
export BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes
O=/pscratch/sd/c/cjacobus/hyppm_runs/inference_opt; G=/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate
for cfg in 6:lc:2:4:0.75 6:lc:1:5:0.7 6:lc:3:3:0.75 8:lc:2:6:0.75 8:lc:3:5:0.7 4:lc:1:3:0.75; do
  np=${cfg%%:*}; sc=${cfg#*:}; tag=lc24vs_${sc//[:.]/_}
  cp $G/lc24_ref.npz $G/${tag}_ref.npz
  echo "=== lightcone $np steps, $sc $(date +%T)"
  LH_NP=$np CH_SCHED=$sc python gate_lc_speed_equivalence.py compare $tag > $O/$tag.log 2>&1; echo "    exit $?"
  grep "^g:\|^m:\|^ge:\|^forward" $O/$tag.log
  echo "=== snapshot $np steps, $sc $(date +%T)"
  CH_SCHED=$sc BENCH_AINI=0.1 BENCH_NP=$np BENCH_2LPT0=1 BENCH_TAG_SUFFIX=_${sc//[:.]/_} python bench_codes_matched_ic.py ours > $O/snap_$tag.log 2>&1; echo "    exit $?"
done
JAX_PLATFORMS=cpu python bench_codes_matched_ic.py compare 2>&1 | grep "ours_cic_a0.1" | cut -c1-240
echo "=== done $(date +%T)"
