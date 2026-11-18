#!/bin/bash
# 2026-10-15 LPT-baseline experiments (run on a free GPU node; ~1.5-2 h). Log: $SCRATCH/hyppm_runs/lpt_experiments/run.log
#  A  buffer-width confirmation (B = 20 gradient anomaly; E1 isolation) vs the periodic C = 512 truth (speed_gate/bwref_ref.npz)
#  B  late 2LPT start x BullFrog step count, single 512^3 box vs Quijote (bench_codes_matched_ic.py ours)
#  C  per-step deviation of the N-body from each particle's 2LPT trajectory (lpt_deviation_stats.py)
#  D  domain of dependence: exact gradient of a target cube vs the linear kernel (lpt_propagation_test.py)
#  then the Quijote scoring of B (bench_codes_matched_ic.py compare)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_NP=16 LH_NDEV=1 LH_IC=fftfree LH_TRACER=heft LH_DEVCACHE=lite BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes
G=/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate
O=/pscratch/sd/c/cjacobus/hyppm_runs/lpt_experiments; mkdir -p $O
PH=${PHASES:-ABCD}
mem() { (mx=0; while kill -0 $1 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -gt "$mx" ] && mx=$u; echo $mx > $2; sleep 0.5; done) & }
go() { # tag, then the command (env assignments allowed via env)
  local tag=$1; shift
  echo "=== $tag $(date +%T)"
  "$@" > $O/$tag.log 2>&1 &
  local p=$!; mem $p $O/$tag.mem; wait $p; local rc=$?
  grep -v -i "warn\|^W10\|rematerial\|rfftn(delta)\|irfftn\|onp.fft" $O/$tag.log | grep "^g:\|^m:\|^ge:\|^forward\|^rep [12]\|^step\|^beyond\|\"tag\"\|Error\|Trace" | cut -c1-260
  echo "    exit $rc, peak GPU MiB $(cat $O/$tag.mem 2>/dev/null)"
}
if [[ $PH == *A* ]]; then
  for t in bw256b20e68:20:68 bw256b20e56r:20:56 bw256b24e60r:24:60; do
    IFS=: read tag b e <<< "$t"; cp $G/bwref_ref.npz $G/${tag}_ref.npz
    go $tag env LH_LR=lptbc LH_NCH=2 LH_NZ=2 GATE_C=256 GATE_B=$b LH_IC_E1=$e python gate_lc_speed_equivalence.py compare $tag
  done
fi
if [[ $PH == *B* ]]; then
  for cfg in 0.0078125:16:0 0.0078125:16:1 0.02:16:1 0.05:16:1 0.1:16:1 0.05:12:1 0.1:12:1 0.05:10:1 0.1:10:1 0.1:8:1; do
    IFS=: read a n l <<< "$cfg"
    go start_a${a}_n${n}_l${l} env BENCH_AINI=$a BENCH_NP=$n BENCH_2LPT0=$l python bench_codes_matched_ic.py ours
  done
fi
if [[ $PH == *C* ]]; then
  go deviation_default python lpt_deviation_stats.py
fi
if [[ $PH == *D* ]]; then
  go propagation env LH_NCH=1 LH_NZ=1 LH_LR=global python lpt_propagation_test.py
fi
echo "=== scoring $(date +%T)"
JAX_PLATFORMS=cpu python bench_codes_matched_ic.py compare 2>&1 | grep "ours" | cut -c1-260
echo "=== done $(date +%T)"
