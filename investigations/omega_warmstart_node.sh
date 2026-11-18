#!/bin/bash
# REALISTIC_HALO_MODEL.md 7.32: truth-free warm starts, two improvements in parallel. Om0 from the Gaussian evidence
# restricted to |k| < OM_EV_KSTART (stratified quantiles of omega_evidence_p128.json) and/or a PHASE WARM-UP that holds
# Omega_m for the first OM_HOLD trajectories (warm-up only; theta free for every counted sample). C re-solved during the
# warm-up only, then frozen (7.31). Arms: A evidence start, no hold (GPU0, 2 chains); B prior-draw start (0.2708 / 0.4144,
# the 7.28 draws) + hold (GPU1, 2 chains); C evidence start + hold (GPU2-3, 4 chains). Usage: bash omega_warmstart_node.sh END
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END=$1; KS=${OM_EV_KSTART:-0.1}
cd /global/u1/c/cjacobus/LocalPM/investigations
COMMON="OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128.npy OM_SHEAR_PRIOR=none"
RUN="OM_REFLECT=1 OM_START=shear OM_EPS0=0.003 OM_EPS_MAX=0.03 OM_NLEAP=30 OM_INTERWEAVE=1 OM_IW_FROM=0 OM_ITERS=5000 \
OM_SNAP_EVERY=25 OM_END_TIME=$END OM_SHEAR_REFRESH=10"
q() {  # q I N -> the (I + 0.5) / N quantile of the evidence posterior restricted to |k| < KS
  python - "$1" "$2" "$KS" <<'PY'
import json, sys, numpy as np
a = json.load(open("/global/u1/c/cjacobus/LocalPM/results/omega_evidence_p128.json"))
g = np.array(a["grid"]); ks = sys.argv[3]
l = np.array([r["loglik_kmax"][ks] for r in a["rows"]]); p = np.exp(l - l.max()); p /= p.sum()
cdf = np.cumsum(p) - 0.5 * p
print(f"{np.interp((int(sys.argv[1]) + 0.5) / int(sys.argv[2]), cdf, g):.4f}")
PY
}
sv() {  # sv GPU TAG CHAIN OM0 -> the Wiener CR at OM0 and its CG shear
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SV_START=wfcr_pcg OM_SV_OM=$4 OM_SV_C=cg OM_SV_N0=0 $COMMON \
      python omega_hmc_open.py shearval > $L/omega-$2-sv-chain$3.out 2>&1
}
go() {  # go GPU TAG CHAIN SHEAR_STATE EXTRA
  env CUDA_VISIBLE_DEVICES=$1 OM_TAG=$2 OM_CHAIN=$3 OM_SHEAR_STATE=$4 $COMMON $RUN $5 \
      python omega_hmc_open.py run > $L/omega-hmc-$2-chain$3-node.out 2>&1
}
for c in 0 1; do
  om=$(q $c 2); echo "A chain $c: Om0 $om"
  ( sv 0 ws_A $c $om && go 0 ws_A $c $R/omega_hmc_ws_A/chain$c/shear_state.npz "OM_WARM=50 OM_SHEAR_REFRESH_UNTIL=50" ) &
  src=$([ $c = 0 ] && echo 0 || echo 2); echo "B chain $c: the 7.28 draw of chain $src"
  ( go 1 ws_B $c $R/omega_hmc_p128shwN/chain$src/shear_state.npz "OM_WARM=150 OM_HOLD_UNTIL=100 OM_SHEAR_REFRESH_UNTIL=150" ) &
done
for c in 0 1 2 3; do
  om=$(q $c 4); g=$((2 + c / 2)); echo "C chain $c: Om0 $om (GPU $g)"
  ( sv $g ws_C $c $om && go $g ws_C $c $R/omega_hmc_ws_C/chain$c/shear_state.npz "OM_WARM=150 OM_HOLD_UNTIL=100 OM_SHEAR_REFRESH_UNTIL=150" ) &
done
wait
