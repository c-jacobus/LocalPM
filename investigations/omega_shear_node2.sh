#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.30 (second launch): the joint shear with C's prior part DROPPED (OM_SHEAR_PRIOR=none: C =
# -H_ss^-1 n J^T dg/dOm, the data-preserving phase change). One chain per GPU: truth start p128shtN chains 0-1 (shared
# shear), truth-free p128shwN chains 0 (0.2708) and 2 (0.4144). Usage: bash omega_shear_node2.sh END_EPOCH
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
COMMON="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128.npy OM_SHEAR_PRIOR=none"
RUN="OM_START=shear OM_SHEAR_REFRESH=25 OM_EPS0=0.003 OM_EPS_MAX=0.03 OM_WARM=50 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 \
OM_ITERS=5000 OM_SNAP_EVERY=50 OM_END_TIME=$END"
cd /global/u1/c/cjacobus/LocalPM/investigations
TS=$R/omega_hmc_p128shtN_shear/chain0/shear_state.npz
( env CUDA_VISIBLE_DEVICES=0 OM_CHAIN=0 OM_TAG=p128shtN_shear OM_SV_START=truth OM_SV_C=cg OM_SV_N0=0 $COMMON \
      python omega_hmc_open.py shearval > $L/omega-p128shtN-sv.out 2>&1
  env CUDA_VISIBLE_DEVICES=0 OM_CHAIN=0 OM_TAG=p128shtN OM_SHEAR_STATE=$TS $COMMON $RUN python omega_hmc_open.py run > $L/omega-hmc-p128shtN-chain0-node.out 2>&1 ) &
( until [ -s $TS ]; do sleep 20; done; sleep 5
  env CUDA_VISIBLE_DEVICES=1 OM_CHAIN=1 OM_TAG=p128shtN OM_SHEAR_STATE=$TS $COMMON $RUN python omega_hmc_open.py run > $L/omega-hmc-p128shtN-chain1-node.out 2>&1 ) &
for c in 0 2; do g=$((c / 2 + 2))
  ( env CUDA_VISIBLE_DEVICES=$g OM_CHAIN=$c OM_TAG=p128shwN OM_SV_START=wfcr_pcg OM_SV_C=cg OM_SV_N0=0 $COMMON \
        python omega_hmc_open.py shearval > $L/omega-p128shwN-sv-chain$c.out 2>&1 &&
    env CUDA_VISIBLE_DEVICES=$g OM_CHAIN=$c OM_TAG=p128shwN OM_SHEAR_STATE=$R/omega_hmc_p128shwN/chain$c/shear_state.npz $COMMON $RUN \
        python omega_hmc_open.py run > $L/omega-hmc-p128shwN-chain$c-node.out 2>&1 ) &
done
wait
