#!/bin/bash
# 2026-10-15: carry the late 2LPT start into the multi-chunk inference. Waits for run_retime_abacus.sh to finish.
#  1  lightcone step convergence at the late start: ref a_ini = 0.1, 24 steps; compare 6 / 8 / 12; and the OLD production
#     configuration against the same ref (its size as a model difference)  [2 x 2 x 2 mosaic, C = 256, lptbc, B = 24]
#  2  MAP smoke, old vs new configuration, 3 iterations each (end-to-end inference-iteration timing)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
until grep -q "=== done" /pscratch/sd/c/cjacobus/hyppm_runs/retime/run.log 2>/dev/null; do sleep 30; done
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export LH_NDEV=1 LH_IC=fftfree LH_TRACER=heft LH_DEVCACHE=lite LH_NCH=2 LH_NZ=2 GATE_C=256
O=/pscratch/sd/c/cjacobus/hyppm_runs/inference_opt; mkdir -p $O
G=/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate
f() { grep "^g:\|^m:\|^ge:\|^forward\|^rep [12]\|Error\|Trace" ; }
NEW="CH_A_INI=0.1 LH_LR=lptbc GATE_B=24 LH_IC_E1=60"
echo "=== ref: a_ini 0.1, 24 steps $(date +%T)"
env $NEW LH_NP=24 python gate_lc_speed_equivalence.py save lc24 > $O/lc24.log 2>&1; echo "    exit $?"; f < $O/lc24.log
for np in 12 8 6; do
  cp $G/lc24_ref.npz $G/lc24vs${np}_ref.npz
  echo "=== a_ini 0.1, $np steps vs 24 $(date +%T)"
  env $NEW LH_NP=$np python gate_lc_speed_equivalence.py compare lc24vs$np > $O/lc$np.log 2>&1; echo "    exit $?"; f < $O/lc$np.log
done
cp $G/lc24_ref.npz $G/lc24vsold_ref.npz
echo "=== OLD production (a_ini 0.01, 16 steps, global LR, B = 32) vs the late-start ref $(date +%T)"
LH_NP=16 LH_LR=global GATE_B=32 python gate_lc_speed_equivalence.py compare lc24vsold > $O/lcold.log 2>&1; echo "    exit $?"; f < $O/lcold.log
for cfg in old new; do
  echo "=== MAP smoke ($cfg) $(date +%T)"
  if [ $cfg = old ]; then E="LH_NP=16 LH_LR=global"; BB=32; else E="LH_NP=6 CH_A_INI=0.1 LH_LR=lptbc LH_IC_E1=60"; BB=24; fi
  rm -rf /pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_mapopt_$cfg
  env $E LA_ITERS=3 LA_SMOKE=1 LA_AUTORESUME=0 timeout 3600 python lightcone_map_sharded.py 256 $BB mapopt_$cfg > $O/map_$cfg.log 2>&1; echo "    exit $?"
  grep "\[pm\]\|\[calib\]\|long range\|^it \|\[anneal\] it\|it [0-9]* \|s/it\|Error\|Trace" $O/map_$cfg.log | tail -12 | cut -c1-240
done
echo "=== done $(date +%T)"
