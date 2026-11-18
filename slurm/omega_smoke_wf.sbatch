#!/bin/bash
#SBATCH --job-name=hyppm-omega-smoke
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 01:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-smoke-wf-%j.out
# REALISTIC_HALO_MODEL.md 7.27, 2026-10-09: smoke gate for the truth-free start (OM_START=wfcr) written while scratch was
# down (untested). GPU0: 128^3 truth-free start, 4 trajectories with a mass refresh and interweaving. GPU1: the 2x box
# (256^3, 500 Mpc/h, 128^3 footprint) -- validate (absolute checks, gradients, the shell Fisher -> omega_fisher_256.npy),
# then 2 truth-free trajectories. Exit 0 only if all pass: the production chains depend on it (afterok).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
rm -rf $R/omega_hmc_p128wfsmoke $R/omega_hmc_p256wfsmoke
CUDA_VISIBLE_DEVICES=0 OM_TAG=p128wfsmoke OM_PARAM=partial OM_TRACER=heft OM_FISHER=$R/omega_fisher_128.npy OM_START=wfcr \
  OM_ITERS=4 OM_WARM=3 OM_REFRESH=1 OM_IW_FROM=0 OM_INTERWEAVE=1 OM_NLEAP=5 OM_EPS0=0.05 OM_MW_MIN=3e4 \
  python omega_hmc_open.py run > $L/omega-smoke-p128wf-$SLURM_JOB_ID.out 2>&1 & a=$!
( export CUDA_VISIBLE_DEVICES=1 OM_RES=256 OM_BOX=500 OM_NC=128 OM_BUF=16 OM_PARAM=partial OM_TRACER=heft
  OM_TAG=p256 OM_FISHER_OUT=$R/omega_fisher_256.npy python omega_hmc_open.py validate > $L/omega-validate-p256-$SLURM_JOB_ID.out 2>&1 || exit 1
  OM_TAG=p256wfsmoke OM_FISHER=$R/omega_fisher_256.npy OM_START=wfcr OM_ITERS=2 OM_WARM=2 OM_REFRESH=1 OM_IW_FROM=0 \
    OM_INTERWEAVE=1 OM_NLEAP=3 OM_EPS0=0.05 OM_MW_MIN=3e4 python omega_hmc_open.py run > $L/omega-smoke-p256wf-$SLURM_JOB_ID.out 2>&1 ) & b=$!
wait $a; ra=$?; wait $b; rb=$?
for f in $R/omega_hmc_p128wfsmoke/chain0/state.npz $R/omega_hmc_p256wfsmoke/chain0/state.npz $R/omega_fisher_256.npy; do
  [ -s $f ] || { echo "MISSING $f"; rb=1; }
done
echo "smoke: p128wf rc=$ra, p256 validate+wf rc=$rb"
[ $ra -eq 0 ] && [ $rb -eq 0 ]
