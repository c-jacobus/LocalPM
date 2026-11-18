#!/bin/bash
#SBATCH --job-name=hyppm-pk-sbi
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 03:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-pk-sbi-%j.out
# SAMPLING_RESULTS.md 9.15 (user, 2026-10-23): Omega_m from the galaxy power spectrum ALONE (Gaussian synthetic likelihood) on
# exactly the forward and mock of the field-level S3 chains (omega_periodic_s3_1node.sbatch): 25 Omega_m x 32 random-phase
# simulations over 4 GPUs (resumable: existing simulations are skipped), then the analysis. investigations/omega_pk_sbi.py.
set -uo pipefail
export OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_PARAM=whitened OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7 \
       OM_TRACER=s3 OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_PAINT_CHUNK=1048576 OM_PACK_CACHE=16 \
       OM_FISHER=/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per128_nb3p3_g2.npy OM_TAG=per128s3x
L=/global/u1/c/cjacobus/LocalPM/results
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST $(date)"
srun --ntasks=4 --ntasks-per-node=4 --gpus-per-node=4 --cpu-bind=cores --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
         XLA_PYTHON_CLIENT_ALLOCATOR=platform CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
  cd /global/u1/c/cjacobus/LocalPM/investigations
  python omega_pk_sbi.py sims $SLURM_PROCID 4 > '$L'/omega-pk-sbi-w$SLURM_PROCID.out 2>&1'
echo "sims done $(date)"
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations && JAX_PLATFORMS=cpu python omega_pk_sbi.py analyze per128s3x
echo "job $SLURM_JOB_ID done $(date)"
