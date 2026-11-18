#!/bin/bash
#SBATCH --job-name=hyppm-omega-hmc
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-hmc-%j.out
# REALISTIC_HALO_MODEL.md 7.27: joint (Omega_m, phases) HMC on the small open box (128^3 super-box, 250 Mpc/h, 64^3
# footprint), Omega_m at fixed sigma_8, HEFT + FoG held, self-consistent mock, PARTIALLY NON-CENTRED phases (a_k = F/(1+F),
# F measured at the truth), started from the truth. Four independent chains (OM_CHAIN 0-3), one per GPU; resumable --
# resubmit to extend (state in $PSCRATCH/hyppm_runs/omega_hmc_<TAG>/chain<k>/state.npz).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
# OM_TRACER heft | s3 and OM_INTERWEAVE (0/1) from --export (7.27); OM_FISHER must be the TRACER's own shell Fisher
export OM_PARAM=partial OM_TRACER=${OM_TRACER:-heft} OM_INTERWEAVE=${OM_INTERWEAVE:-0}
export OM_FISHER=${OM_FISHER:-/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_128.npy} OM_TAG=${OM_TAG:-p128}
export OM_ITERS=${OM_ITERS:-1500} OM_WARM=${OM_WARM:-50} OM_NLEAP=${OM_NLEAP:-10} OM_EPS0=${OM_EPS0:-0.05}
END=$(date -d "$(squeue -j $SLURM_JOB_ID -h -o %e)" +%s); export OM_END_TIME=$((END - 300))
cd /global/u1/c/cjacobus/LocalPM/investigations
for k in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$k OM_CHAIN=$k python omega_hmc_open.py run > /global/u1/c/cjacobus/LocalPM/results/omega-hmc-${OM_TAG}-chain$k-$SLURM_JOB_ID.out 2>&1 &
done
wait
