#!/bin/bash
# SAMPLING_RESULTS.md 9.11: one joint (Omega_m, phases) chain per GPU on a FULLY OBSERVED PERIODIC box (footprint = the
# whole box, ghosts wrapped periodically, whitened coordinates + likelihood CG shear, level-2 pyramid likelihood,
# per-k mass 1 + F from the box's own level-2 Fisher). Run by srun as one task per GPU; the chain index is SLURM_PROCID.
# First job: shearval (masked-PCG Wiener CR at the chain's prior-draw Omega_m, CG shear), then run; later jobs resume.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
RES=$1; TAG=$2; END=$3; CGI=${4:-100}
C=$SLURM_PROCID
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
B=$(python3 -c "print($RES*250/128)")
OMS=(0.2708 0.3516 0.4144 0.3972 0.3674 0.2559 0.2975 0.3855)
G="OM_RES=$RES OM_BOX=$B OM_NC=$RES OM_BUF=16 OM_PARAM=whitened OM_TRACER=heft OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none \
OM_FISHER=${OM_FISHER_FILE:-$R/omega_fisher_per${RES}_g2.npy} OM_LO=0.1 OM_HI=0.7 OM_TAG=$TAG OM_CHAIN=$C ${OM_EXTRA:-}"
SS=$R/omega_hmc_$TAG/chain$C/shear_state.npz
if [ ! -s $SS ]; then
  SVOM="OM_SV_OM=${OMS[$C]}"; [ -n "${OM_START_SBI:-}" ] && SVOM=""     # 9.18: SBI-posterior start (drawn in shearval)
  env $G OM_SV_START=wfcr_pcg $SVOM OM_SV_C=cg OM_SV_N0=0 OM_SV_CG_TOL=1e-4 OM_SV_CG_ITERS=$CGI OM_SV_MTH=300 \
      python omega_hmc_open.py shearval >> $L/omega-$TAG-sv-chain$C.out 2>&1 || exit 1
fi
env $G OM_SHEAR_STATE=$SS OM_START=shear OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=120 OM_HOLD_WIN=15 \
    OM_ADAPT_AFTER=40 OM_SV_MTH=300 OM_SV_CG_TOL=1e-4 OM_SV_CG_ITERS=$CGI OM_SHEAR_REFRESH=0 OM_EPS0=0.003 OM_EPS_MAX=${OM_EPS_MAX_RUN:-0.05} \
    OM_NLEAP=20 OM_INTERWEAVE=0 OM_FRAME_EVERY=100000 OM_SNAP_EVERY=10 OM_ITERS=100000 OM_END_TIME=$END \
    python omega_hmc_open.py run >> $L/omega-hmc-$TAG-chain$C.out 2>&1
