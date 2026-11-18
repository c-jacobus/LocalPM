#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.34: the CONVOLUTIONAL MULTI-SCALE (pooled Haar, l = 2) likelihood as the sampling target on the
# open box. GPUs 0-2: truth-free chains from PRIOR DRAWS (pc_w 0-3) + truth-start references (pc_t 0-1); GPU 3: the linear
# toy with the pooled likelihood (l = 1; against its exact marginal) and a truth-start chain on mock seed 1 (pc_s1t).
# Warm-up: Omega_m held until the phases' U plateaus (OM_HOLD_AUTO), final CG shear at release, C FROZEN, then joint HMC.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
P128="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_POOL=2 OM_SHEAR_PRIOR=none"
PTOY="OM_TOY=1 OM_RES=32 OM_BOX=62.5 OM_NC=16 OM_BUF=4 OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_toy32_pool1.npy OM_LIK_POOL=1 OM_SHEAR_PRIOR=none"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=50 OM_HOLD_MAX=200 OM_HOLD_WIN=25 OM_ADAPT_AFTER=50 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
sv() {  # sv GPU TAG CHAIN START CONF EXTRA
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SV_START=$4 OM_SV_C=cg OM_SV_N0=0 $5 $6 \
      python omega_hmc_open.py shearval > $L/omega-$2-sv-chain$3.out 2>&1
}
go() {  # go GPU TAG CHAIN CONF EXTRA
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz $4 $RUN $5 \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
for c in 0 1 2 3; do g=$((c % 3)); ( sv $g pc_w $c wfcr_pcg "$P128" "" && go $g pc_w $c "$P128" "OM_EPS_MAX=0.05" ) & done
for c in 0 1; do g=$((c + 1)); ( sv $g pc_t $c truth "$P128" "" && go $g pc_t $c "$P128" "OM_EPS_MAX=0.05" ) & done
( sv 3 pc_s1t 0 truth "$P128" "OM_SEED=1" && go 3 pc_s1t 0 "$P128" "OM_SEED=1 OM_EPS_MAX=0.05" ) &
( sv 3 pc_toy 0 truth "$PTOY" "OM_SV_MTH=150" && \
  for c in 0 1 2 3; do go 3 pc_toy $c "$PTOY" "OM_SHEAR_STATE=$R/omega_hmc_pc_toy/chain0/shear_state.npz OM_EPS_MAX=0.3 OM_FRAME_EVERY=100000" & done; wait ) &
wait
