#!/bin/bash
# 2026-10-15: IC / HEFT / output-assembly speedups, each compared against the old-path reference heftopt_ref.npz
# (2 x 2 x 2 C = 256, HEFT channels, new default dynamics, LH_PLC_SLABS=0, old HEFT per-channel deposits).
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
O=/pscratch/sd/c/cjacobus/hyppm_runs/inference_opt; G=/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate
: # reference already saved
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_NDEV=1 LH_IC=fftfree LH_TRACER=heft LH_DEVCACHE=lite LH_NCH=2 LH_NZ=2 GATE_C=256
mem() { (mx=0; while kill -0 $1 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -gt "$mx" ] && mx=$u; echo $mx > $2; sleep 0.5; done) & }
run() { local tag=$1; shift; cp $G/heftopt_ref.npz $G/${tag}_ref.npz; echo "=== $tag: $* $(date +%T)"
  env "$@" python gate_lc_speed_equivalence.py compare $tag > $O/$tag.log 2>&1 &
  local p=$!; mem $p $O/$tag.mem; wait $p; echo "    exit $?, peak GPU MiB $(cat $O/$tag.mem)"
  grep "^g:\|^m:\|^ge:\|^forward\|Error\|RESOURCE" $O/$tag.log | cut -c1-200; }

run heftopt_new LH_PLC_SLABS=1
run heftopt_lp2 LH_PLC_SLABS=1 LH_LP_ORDER=2
run heftopt_full LH_PLC_SLABS=1 LH_DEVCACHE=full
echo "=== done $(date +%T)"
