#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 01:15:00
#SBATCH -J muse-movie
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/muse-movie-%j.out
# MUSE-like MAP search animation on the DM-only self-mock (SAMPLING_RESULTS 9.157 / 9.158). MM_TAG, MM_START_AMP, MM_NS, MM_ITERS from the environment.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
export RES=128
source cosmo3_sbi_env.sh >/dev/null 2>&1
export OM_LIK_GPYR=2 OM_NBAR=0.0687 OM_FISHER=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_b500_dm_pyrL2.npy
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false SB_N=0 SB_RUN=gate_alpha
export MM_TAG=${MM_TAG:-muserand} MM_START_AMP=${MM_START_AMP:-1}
python cosmo3_muse_movie.py
python render_jdm_chain_movie6.py jdm_self_L2 $MM_TAG --fps 12 2>&1 | grep -v "findfont"
