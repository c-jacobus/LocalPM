#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.30: the joint-shear small-box test on one 4-GPU node. GPU g runs truth-free chain g (tag
# p128shw: Wiener CR at the chain's prior-draw Omega_m, its own CG shear) and truth-start chain g (tag p128sht: the true
# phases at 0.3175, one shared CG shear computed by chain 0). Sheared HMC, exact target, theta free, C refreshed every
# OM_SHEAR_REFRESH trajectories. Usage: bash omega_shear_node.sh END_EPOCH
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1
COMMON="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128.npy"
RUN="OM_START=shear OM_SHEAR_REFRESH=25 OM_EPS0=0.003 OM_EPS_MAX=0.03 OM_WARM=50 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 \
OM_ITERS=5000 OM_SNAP_EVERY=50 OM_END_TIME=$END"
cd /global/u1/c/cjacobus/LocalPM/investigations
TS=$R/omega_hmc_p128sht_shear/chain0/shear_state.npz
for g in 0 1 2 3; do
  ( env CUDA_VISIBLE_DEVICES=$g OM_CHAIN=$g OM_TAG=p128shw OM_SV_START=wfcr_pcg OM_SV_C=cg OM_SV_N0=0 $COMMON \
        python omega_hmc_open.py shearval > $L/omega-p128shw-sv-chain$g.out 2>&1 &&
    env CUDA_VISIBLE_DEVICES=$g OM_CHAIN=$g OM_TAG=p128shw OM_SHEAR_STATE=$R/omega_hmc_p128shw/chain$g/shear_state.npz $COMMON $RUN \
        python omega_hmc_open.py run > $L/omega-hmc-p128shw-chain$g-node.out 2>&1 ) &
  ( if [ $g = 0 ]; then
      env CUDA_VISIBLE_DEVICES=$g OM_CHAIN=0 OM_TAG=p128sht_shear OM_SV_START=truth OM_SV_C=cg OM_SV_N0=0 $COMMON \
          python omega_hmc_open.py shearval > $L/omega-p128sht-sv.out 2>&1
    else
      until [ -s $TS ]; do sleep 20; done; sleep 5
    fi
    env CUDA_VISIBLE_DEVICES=$g OM_CHAIN=$g OM_TAG=p128sht OM_SHEAR_STATE=$TS $COMMON $RUN \
        python omega_hmc_open.py run > $L/omega-hmc-p128sht-chain$g-node.out 2>&1 ) &
done
wait
