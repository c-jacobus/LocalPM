#!/bin/bash
# SAMPLING_RESULTS.md 9.8: mixing arms continued from the whitened wh_w chains 0 and 2 (one chain per GPU):
#   wh_sl -- + 3 Omega_m-only slice updates at fixed s' per trajectory (OM_OMSLICE=3, width 0.03);
#   wh_ep -- step cap raised to 0.1, L 60 (jittered 0.8-1.2x), dual averaging restarted for 30 trajectories.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
W="OM_PARAM=whitened OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=120 OM_HOLD_WIN=15 OM_ADAPT_AFTER=40 \
OM_SV_MTH=300 OM_SV_CG_TOL=1e-4 OM_SV_CG_ITERS=600 OM_SHEAR_REFRESH=0 OM_EPS0=0.003 \
OM_INTERWEAVE=0 OM_FRAME_EVERY=100000 OM_SNAP_EVERY=10 OM_ITERS=100000 OM_END_TIME=$END"
run() {  # GPU TAG CHAIN EXTRA
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz $W $RUN $4 \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
SL="OM_OMSLICE=3 OM_OMSLICE_W=0.03 OM_OMSLICE_M=3 OM_EPS_MAX=0.05 OM_NLEAP=30"
EP="OM_EPS_MAX=0.1 OM_NLEAP=60"
run 0 wh_sl 0 "$SL" & run 1 wh_sl 2 "$SL" & run 2 wh_ep 0 "$EP" & run 3 wh_ep 2 "$EP" &
wait
