#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.37: level-2 Gaussian-pyramid target, 4 MATCHED PAIRS (same start, shear, seeds), with
# (g2_hop) and without (g2_nohop) the basin-hop move (Omega_m -> Omega_m + Delta at fixed sheared phases, |Delta| in
# [0.03, 0.15], 4 tries/trajectory). Longer adaptation with a RECALIBRATED theta mass (1/var since release, floor sigma 0.04)
# and a lower release floor (OM_SV_MTH=1600, sigma 0.025). Starts: chains 0 (0.271) and 5 (0.256) below truth, 2 (0.414)
# and 3 (0.397) above. One pair per GPU.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
cd /global/u1/c/cjacobus/LocalPM/investigations
C2="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128_pool2.npy OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none"
RUN="OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=120 OM_HOLD_WIN=15 OM_ADAPT_AFTER=60 \
OM_SV_MTH=1600 OM_MTH_ADAPT=1 OM_MTH_SIGMA_MAX=0.04 \
OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=0.05 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 OM_SNAP_EVERY=25 OM_END_TIME=$END"
HOP="OM_HOP=1 OM_HOP_TRIES=4 OM_HOP_MIN=0.03 OM_HOP_MAX=0.15"
run() {  # GPU TAG CHAIN EXTRA
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$R/omega_hmc_$2/chain$3/shear_state.npz $C2 $RUN $4 \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
pair() {  # GPU CHAIN
  run $1 g2_nohop $2 "" & run $1 g2_hop $2 "$HOP" & wait
}
pair 0 0 & pair 1 2 & pair 2 3 &
# chain 5 has no level-2 shear state yet: solve it once, share it between the pair
( mkdir -p $R/omega_hmc_g2_hop/chain5
  env CUDA_VISIBLE_DEVICES=3 OM_TAG=g2_nohop OM_CHAIN=5 OM_SV_START=wfcr_pcg OM_SV_C=cg OM_SV_N0=0 $C2 \
      python omega_hmc_open.py shearval > $L/omega-g2_nohop-sv-chain5.out 2>&1 && \
  cp $R/omega_hmc_g2_nohop/chain5/shear_state.npz $R/omega_hmc_g2_hop/chain5/ && pair 3 5 ) &
wait
