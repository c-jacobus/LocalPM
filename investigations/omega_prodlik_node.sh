#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.33: the PRODUCTION band-limited likelihood (smoothstep k_cap 0.4, width 6, squared) on the
# open box; truth-free chains from PRIOR DRAWS in Omega_m (tag pl_w, chains 0-3) and truth-start references (pl_t, 0-1).
# Warm-up: Omega_m held until the phases' U plateaus (OM_HOLD_AUTO, min 50 / max 200 / window 25), then the final CG shear
# at the relaxed state, C FROZEN, 50 trajectories of step adaptation, then joint HMC with everything free.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
COMMON="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_k04.npy OM_LIK_KCAP=0.4 OM_SHEAR_PRIOR=none"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=50 OM_HOLD_MAX=200 OM_HOLD_WIN=25 OM_ADAPT_AFTER=50 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
sv() {  # sv GPU TAG CHAIN START
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SV_START=$4 OM_SV_C=cg OM_SV_N0=0 $COMMON \
      python omega_hmc_open.py shearval > $L/omega-$2-sv-chain$3.out 2>&1
}
go() {  # go GPU TAG CHAIN
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz $COMMON $RUN \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
for c in 0 1 2 3; do ( sv $c pl_w $c wfcr_pcg && go $c pl_w $c ) & done
for c in 0 1; do ( sv $c pl_t $c truth && go $c pl_t $c ) & done
wait
