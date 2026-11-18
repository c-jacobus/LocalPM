#!/bin/bash
# SAMPLING_RESULTS.md 9.24 (2026-10-27, user: "switch existing jobs to the faster model on different seeds"): the MULTI-SEED bias
# test on the 9.20 fix with the 9.22 split forward, one joint (Omega_m, phases) chain per GPU. Since 2026-10-28 TRUTH-FREE ONLY (user):
#   PROCID 0-3: HEFT + FoG seeds 5-8 (tag msh_s<seed>), 4-7: S3 (tag mss3_s<seed>) seed 7 c2, seed 8 c2, seed 1 c0 + c2 (see below);
#   HEFT chain 0 (WF-CR start at Omega_m 0.2708) for seeds 5-6, chain 2 (start 0.4144) for seeds 7-8. (Before: truth-start chain 3 controls, SAMPLING_RESULTS 9.24-9.25.)
# Mock = OM_SEED phases + OM_NOISE_SEED = 12345 + seed noise. Fully observed PERIODIC 128^3 box (250 Mpc/h), OM_FORWARD=split
# (production split-gravity BullFrog, 2LPT a = 0.1, 12 steps, Omega_m an on-device spline), partial coordinates, no shear, level-2
# pyramid, TSC N-body + painting, exact LOS FoG, prior U[0.1, 0.7], release gate, Stein. Seeds 1-4 (HEFT, truth + WF-CR) ran on the
# interactive node. Later jobs of the series resume from state.npz; a gate-stopped chain does not resume.
# (Until 2026-10-27 this script ran the OLD forward on mock seed 0, tags per128s3p / per128hp: 9.21 / 9.23.)
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
END=$1
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
P=$SLURM_PROCID
# 2026-10-28 (user: "we will use truth-free only from now on"): every task is a TRUTH-FREE chain (chain 0: masked-PCG Wiener CR at a
# prior draw of Omega_m on [0.22, 0.43]). PROCID 0-3: HEFT seeds 5-8 (new chains); 4-7: S3 seeds 5-8 (5, 6 resume the interactive
# node's truth-free chains; 7, 8 new). The truth-start chains (chain 3) are no longer run.
SD=$(( 5 + P % 4 ))
if [ $P -lt 4 ]; then
  TAG=msh_s$SD; TR="OM_TRACER=heft"; FISH=$R/omega_fisher_per128_nb3p3_g2.npy
else
  TAG=mss3_s$SD; TR="OM_TRACER=s3"; FISH=$R/omega_fisher_per128_s3x_g2.npy
fi
C=0; [ $SD -ge 7 ] && C=2      # seeds 7-8 start ABOVE (chain 2 draws Omega_m 0.4144; chain 0 draws 0.2708): the set brackets
# 2026-10-28 (user: "run the truth free chains here on this node"): the interactive node owns S3 seeds 0 / 5 / 6 (chains 0 + 2) and
# seeds 7 / 8 chain 0, so the S3 tasks here take only chains nobody else writes: seed 7 c2, seed 8 c2, seed 1 c0 + c2 (a new S3 mock)
if [ $P -ge 4 ]; then case $P in 4) SD=7; C=2;; 5) SD=8; C=2;; 6) SD=1; C=0;; 7) SD=1; C=2;; esac; TAG=mss3_s$SD; fi
echo "task $P host $(hostname) GPU $SLURM_LOCALID: tag $TAG seed $SD chain $C (truth-free WF-CR start) end $(date -d @$END)"
env OM_FORWARD=split OM_SEED=$SD OM_NOISE_SEED=$(( 12345 + SD )) OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_PARAM=partial $TR \
    OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_PAINT_CHUNK=1048576 OM_LIK_GPYR=2 OM_FISHER=$FISH OM_LO=0.1 OM_HI=0.7 \
    OM_TAG=$TAG OM_CHAIN=$C OM_START=wfcr_pcg OM_START_LO=0.22 OM_START_HI=0.43 OM_MASS_FISHER=1 OM_RELEASE_GATE=1 OM_RELEASE_GATE_NSIG=5 OM_STEIN=1 OM_MW_MIN=3000 \
    OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=30 OM_HOLD_MAX=120 OM_HOLD_WIN=15 OM_ADAPT_AFTER=40 OM_SHEAR_REFRESH=0 OM_INTERWEAVE=0 \
    OM_EPS0=0.003 OM_EPS_MAX=0.1 OM_NLEAP=20 OM_FRAME_EVERY=100000 OM_SNAP_EVERY=10 OM_ITERS=100000 OM_END_TIME=$END \
    python omega_hmc_open.py run >> $L/omega-hmc-$TAG-chain$C.out 2>&1
echo "task $P exit $?"
