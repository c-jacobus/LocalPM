#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.36: the GAUSSIAN-PYRAMID likelihood with the ladder STOPPED AT LEVEL 2 (target: the level-2
# pyramid projection, k ~ 0.4, the smooth rung of the 7.35 cleanliness test). Standard protocol: Omega_m held until the
# phases plateau (min 30), final CG shear at release, C frozen, 30 trajectories of step adaptation, then joint HMC.
# Truth-free chains 0-3 from the prior draws (tag g2_w), truth-start references 0-1 (g2_t).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
C2="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=150 OM_HOLD_WIN=15 OM_ADAPT_AFTER=30 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
one() {  # one GPU TAG CHAIN START
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SV_START=$4 OM_SV_C=cg OM_SV_N0=0 $C2 \
      python omega_hmc_open.py shearval > $L/omega-$2-sv-chain$3.out 2>&1 && \
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz $C2 $RUN \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
one 0 g2_w 0 wfcr_pcg & one 0 g2_t 0 truth &
one 1 g2_w 1 wfcr_pcg & one 1 g2_t 1 truth &
one 2 g2_w 2 wfcr_pcg &
one 3 g2_w 3 wfcr_pcg &
wait
