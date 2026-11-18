#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 03:00:00 -J hyppm-omega-512smoke
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/omega-512-smoke-%j.out
# 2026-10-27 (user: "port the reversible adjoint and run the 512^3 smoke"): the joint (Omega_m, phases) sampler on a PERIODIC 512^3 /
# 1 Gpc/h box, split forward, float32 forward + float64 sums (OM_F32), reversible N-body adjoint (OM_REVERSIBLE), HEFT + exact FoG,
# TSC/TSC, level-2 pyramid. One GPU (the 57 GB jupyter host cap killed it interactively at 58 GB RSS). Stages: (1) the gradient: memory,
# time, finite differences; (2) validate -> the 512^3 shell Fisher; (3) a 6-trajectory truth-start chain in partial coordinates.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform CUDA_VISIBLE_DEVICES=0
cd /global/u1/c/cjacobus/LocalPM/investigations
R=/pscratch/sd/c/cjacobus/hyppm_runs; O=/global/u1/c/cjacobus/LocalPM/results
G="OM_FORWARD=split OM_SEED=1 OM_NOISE_SEED=12346 OM_RES=512 OM_BOX=1000.0 OM_NC=512 OM_BUF=16 OM_TRACER=heft OM_FOG_KERNEL=exact
   OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_PAINT_CHUNK=1048576 OM_LIK_GPYR=2 OM_LO=0.1 OM_HI=0.7 OM_F32=1 OM_REVERSIBLE=1"
FISH=$R/omega_fisher_per512_split_heft_g2.npy
echo "=== $(date +%T) (1) gradient"
env $G OM_PARAM=whitened RC_HS=1e-3,1e-4 /usr/bin/time -v python omega_rev_check.py $R/omega_rev512.npz 2>&1 \
  | grep -E "revcheck|ABSOLUTE|Error|RESOURCE|Traceback|Maximum resident" | cut -c1-300
echo "=== $(date +%T) (2) validate -> Fisher"
env $G OM_PARAM=whitened OM_TAG=val512 OM_FISHER_OUT=$FISH /usr/bin/time -v python omega_hmc_open.py validate 2>&1 \
  | grep -E "\[val\]|Error|RESOURCE|Traceback|Maximum resident" | cut -c1-300
echo "=== $(date +%T) (3) chain"
rm -rf "${R:?}/omega_hmc_smoke512"
env $G OM_PARAM=partial OM_FISHER=$FISH OM_TAG=smoke512 OM_CHAIN=3 OM_START=truth OM_MASS_FISHER=1 OM_RELEASE_GATE=1 \
    OM_RELEASE_GATE_NSIG=5 OM_STEIN=1 OM_MW_MIN=3000 OM_REFLECT=1 OM_HOLD_AUTO=1 OM_HOLD_MIN=3 OM_HOLD_MAX=4 OM_HOLD_WIN=2 \
    OM_ADAPT_AFTER=40 OM_SHEAR_REFRESH=0 OM_INTERWEAVE=0 OM_EPS0=0.003 OM_EPS_MAX=0.1 OM_NLEAP=20 OM_FRAME_EVERY=100000 \
    OM_SNAP_EVERY=10 OM_ITERS=6 /usr/bin/time -v python omega_hmc_open.py run > $O/omega-512-smoke-${SLURM_JOB_ID}-chain.log 2>&1
grep -E "\[run\]|\[stein\]|RELEASE|Error|RESOURCE|Traceback|Maximum resident" $O/omega-512-smoke-${SLURM_JOB_ID}-chain.log | tail -20 | cut -c1-300
