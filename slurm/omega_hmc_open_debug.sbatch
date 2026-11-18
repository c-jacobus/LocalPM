#!/bin/bash
#SBATCH --job-name=hyppm-omega-dbg
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-hmc-dbg-%j.out
# REALISTIC_HALO_MODEL.md 7.27: a 30-min debug test of ONE joint (Omega_m, phases) chain (OM_CHAIN from --export),
# the same configuration as omega_hmc_open.sbatch but its own tag (p128dbg) so its state never collides with the
# regular job's chains.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OM_PARAM=partial OM_FISHER=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_128.npy OM_TAG=p128dbg
export OM_ITERS=${OM_ITERS:-1500} OM_WARM=${OM_WARM:-50} OM_NLEAP=${OM_NLEAP:-10} OM_EPS0=0.05
END=$(date -d "$(squeue -j $SLURM_JOB_ID -h -o %e)" +%s); export OM_END_TIME=$((END - 120))
cd /global/u1/c/cjacobus/LocalPM/investigations
python omega_hmc_open.py run
