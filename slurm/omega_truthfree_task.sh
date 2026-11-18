#!/bin/bash
# SAMPLING_RESULTS 9.26-9.27 (2026-10-28, user: "set up and queue a family of 1-node 4-hour jobs to continue these chains"): one
# TRUTH-FREE joint (Omega_m, phases) chain per GPU. Args: END SPEC0 SPEC1 SPEC2 SPEC3, SPEC = tracer:tag:chain:seed; this task runs
# SPEC[$SLURM_LOCALID]. Chain 0 = WF-CR start at Omega_m 0.2708 (from below), chain 2 = 0.4144 (from above); a resumed chain continues
# from its state.npz (a gate-stopped one does not). Settings = 9.20 / 9.22 (split forward, partial coordinates, level-2 pyramid, TSC,
# exact FoG, U[0.1, 0.7], release gate, Stein); mock = OM_SEED phases + noise 12345 + seed.
# 2026-10-29: hold 200-400 (was 30-120): the fixed-Omega_m score test (9.33) shows the phases need > 300 trajectories to
# equilibrate; a shorter hold makes the release gate read the relaxation transient (msh_s5 c0 stopped at -5.13).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
END=$1; shift; SPECS=("$@")
IFS=: read -r TRC TAG C SD <<< "${SPECS[$SLURM_LOCALID]}"
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
if [ "$TRC" = heft ]; then FISH=$R/omega_fisher_per128_nb3p3_g2.npy; else FISH=$R/omega_fisher_per128_s3x_g2.npy; fi
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "task $SLURM_PROCID host $(hostname) GPU $SLURM_LOCALID: $TRC $TAG chain $C seed $SD end $(date -d @$END)"
env OM_FORWARD=split OM_SEED=$SD OM_NOISE_SEED=$(( 12345 + SD )) OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_PARAM=partial \
    OM_TRACER=$TRC OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_PAINT_CHUNK=1048576 OM_LIK_GPYR=2 OM_FISHER=$FISH \
    OM_LO=0.1 OM_HI=0.7 OM_TAG=$TAG OM_CHAIN=$C OM_START=wfcr_pcg OM_START_LO=0.22 OM_START_HI=0.43 OM_MASS_FISHER=1 \
    OM_RELEASE_GATE=1 OM_RELEASE_GATE_NSIG=5 OM_STEIN=1 OM_MW_MIN=3000 OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=200 OM_HOLD_MAX=400 \
    OM_HOLD_WIN=50 OM_ADAPT_AFTER=40 OM_SHEAR_REFRESH=0 OM_INTERWEAVE=0 OM_EPS0=0.003 OM_EPS_MAX=0.1 OM_NLEAP=20 \
    OM_FRAME_EVERY=100000 OM_SNAP_EVERY=10 OM_ITERS=1000000 OM_END_TIME=$END \
    python omega_hmc_open.py run >> $L/omega-hmc-$TAG-chain$C.out 2>&1
echo "task $SLURM_PROCID exit $?"
