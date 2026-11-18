#!/bin/bash
# SAMPLING_RESULTS.md 9.3-9.4 V3 (truth start, tag wh_t) and V4 (4 truth-free chains from the prior draws, tag wh_w):
# whitened coordinates + the likelihood-only CG shear (tight solve), theta mass = the measured Schur (floor 300),
# no interweaving, prior box U[0.1, 0.7].
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
W="OM_PARAM=whitened OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=120 OM_HOLD_WIN=15 OM_ADAPT_AFTER=40 \
OM_SV_MTH=300 OM_SV_CG_TOL=1e-4 OM_SV_CG_ITERS=600 OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 \
OM_INTERWEAVE=0 OM_FRAME_EVERY=10 OM_SNAP_EVERY=10 OM_ITERS=5000 OM_END_TIME=$END"
run() {  # GPU TAG CHAIN
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz $W $RUN \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
run 0 wh_t 0 & run 0 wh_w 1 & run 1 wh_w 0 & run 2 wh_w 2 & run 3 wh_w 3 &
wait
