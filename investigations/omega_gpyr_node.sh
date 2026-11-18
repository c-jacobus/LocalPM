#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.35: the GAUSSIAN-PYRAMID likelihood (target: level 1, all scales up to k ~ 1). GPUs 0-1:
# replica exchange over levels 1-4 (truth-free, prior-draw chains 2 and 0); GPUs 2-3: the level-1 target alone with the
# standard protocol (auto hold, final shear at release, C frozen): truth-free chains 1, 3, 2 and a truth start.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
C1="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool1.npy OM_SHEAR_PRIOR=none"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=50 OM_HOLD_MAX=200 OM_HOLD_WIN=25 OM_ADAPT_AFTER=50 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
pt() { env CUDA_VISIBLE_DEVICES=$1 OM_TAG=gp_pt OM_CHAIN=$2 $C1 OM_PT_LEVELS=1,2,3,4 OM_PT_HOLD=30 OM_PT_ADAPT=30 OM_PT_START=wfcr_pcg \
          OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 OM_ITERS=5000 OM_END_TIME=$END python omega_hmc_open.py pt > $L/omega-gp_pt-chain$2.out 2>&1; }
one() {  # one GPU TAG CHAIN START
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SV_START=$4 OM_SV_C=cg OM_SV_N0=0 OM_LIK_GPYR=1 $C1 \
      python omega_hmc_open.py shearval > $L/omega-$2-sv-chain$3.out 2>&1 && \
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz OM_LIK_GPYR=1 $C1 $RUN \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
pt 0 2 & pt 1 0 &
one 2 gp_w 1 wfcr_pcg & one 2 gp_w 3 wfcr_pcg &
one 3 gp_w 2 wfcr_pcg & one 3 gp_t 0 truth &
wait
