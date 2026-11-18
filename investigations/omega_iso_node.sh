#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.31: isolation tests for the 7.30 drift to the Om prior wall. All truth start (the p128shtN shear),
# reflection on, C's prior part dropped. GPU0: interweaving OFF (refresh 25); GPU1: refresh OFF (interweaving on);
# GPU2: both OFF (plain sheared HMC). Two chains per GPU. Usage: bash omega_iso_node.sh END_EPOCH
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
TS=$R/omega_hmc_p128shtN_shear/chain0/shear_state.npz
COMMON="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128.npy OM_SHEAR_PRIOR=none OM_REFLECT=1 OM_START=shear \
OM_SHEAR_STATE=$TS OM_EPS0=0.003 OM_EPS_MAX=0.03 OM_WARM=50 OM_NLEAP=30 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
cd /global/u1/c/cjacobus/LocalPM/investigations
run() {  # run GPU TAG CHAIN EXTRA
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 $COMMON $4 python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
for c in 0 1; do
  run 0 iso_noiw  $c "OM_INTERWEAVE=0 OM_SHEAR_REFRESH=25" &
  run 1 iso_noref $c "OM_INTERWEAVE=1 OM_SHEAR_REFRESH=0" &
  run 2 iso_pure  $c "OM_INTERWEAVE=0 OM_SHEAR_REFRESH=0" &
done
wait
