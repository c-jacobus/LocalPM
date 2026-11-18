#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.38: the 7.37 chains continued under a WIDE Omega_m prior, U[0.055, 1.0] (the model needs
# Omega_c = Omega_m - Omega_b > 0, Omega_b = 0.049 fixed), no hop, theta step sigma 0.03. 8 chains (tag g2_wide), 2 per GPU.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
C2="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.055 OM_HI=1.0"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=120 OM_HOLD_WIN=15 OM_ADAPT_AFTER=60 \
OM_MTH_ADAPT=0 OM_MTH_SET=0.03 OM_MTH_SET_ADAPT=30 OM_PACK_CACHE=300 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
run() {  # GPU CHAIN
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=g2_wide OM_CHAIN=$2 OM_SHEAR_STATE=$R/omega_hmc_g2_wide/chain$2/shear_state.npz $C2 $RUN \
      python omega_hmc_open.py run > $L/omega-hmc-g2_wide-chain$2-node.out 2>&1
}
run 0 0 & run 0 1 & run 1 2 & run 1 4 & run 2 3 & run 2 6 & run 3 5 & run 3 7 &
wait
