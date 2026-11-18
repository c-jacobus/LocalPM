#!/bin/bash
# SAMPLING_RESULTS.md 9.3-9.4: the whitened-coordinate fix. V1 (truth, CG 600 and 1200 iterations), V1b (Wiener CR at the
# chain-0 / chain-2 prior draws), V2 (the linear toy against its exact pooled marginal, 4 chains, full protocol).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
W="OM_PARAM=whitened OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7"
SV="OM_SV_C=cg OM_SV_N0=0 OM_SV_CG_TOL=1e-4 OM_SV_MTH=300"
sv() {  # GPU TAG CHAIN START OM ITERS CONF
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SV_START=$4 OM_SV_OM=$5 OM_SV_CG_ITERS=$6 $7 $SV \
      python omega_hmc_open.py shearval > $L/omega-$2-sv-chain$3.out 2>&1
}
sv 0 wh_t 0 truth 0.3175 600 "$W" &
sv 0 wh_t1200 0 truth 0.3175 1200 "$W" &
sv 1 wh_w 0 wfcr_pcg 0.2708 600 "$W" &
sv 2 wh_w 2 wfcr_pcg 0.4144 600 "$W" &
# V2: the toy (prior box 0.2-0.45, as its exact marginal)
TOY="OM_TOY=1 OM_RES=32 OM_BOX=62.5 OM_NC=16 OM_BUF=4 OM_PARAM=whitened OM_TRACER=heft OM_FISHER=$R/omega_fisher_toy32_pool1.npy OM_LIK_POOL=1 OM_SHEAR_PRIOR=none"
TRUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=50 OM_HOLD_MAX=200 OM_HOLD_WIN=25 OM_ADAPT_AFTER=50 OM_SV_MTH=100 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.3 OM_NLEAP=30 OM_INTERWEAVE=0 OM_ITERS=100000 OM_SNAP_EVERY=25 OM_FRAME_EVERY=100000 OM_END_TIME=$END"
( env CUDA_VISIBLE_DEVICES=3 OM_TAG=wh_toy OM_CHAIN=0 OM_SV_START=truth OM_SV_C=cg OM_SV_N0=0 OM_SV_CG_TOL=1e-4 OM_SV_CG_ITERS=600 OM_SV_MTH=100 $TOY \
      python omega_hmc_open.py shearval > $L/omega-wh_toy-sv-chain0.out 2>&1 && \
  for c in 0 1 2 3; do
    env CUDA_VISIBLE_DEVICES=3 OM_TAG=wh_toy OM_CHAIN=$c OM_SHEAR_STATE=$R/omega_hmc_wh_toy/chain0/shear_state.npz $TOY $TRUN \
        python omega_hmc_open.py run > $L/omega-hmc-wh_toy-chain$c-node.out 2>&1 &
  done; wait ) &
wait
