#!/bin/bash
#SBATCH --job-name=hyppm-pkfix
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-pkfix-long-%j.out
# SAMPLING_RESULTS.md 9.16 (user, 2026-10-23): LONGER fixed-phase P(k) HMC chains for Omega_m -- phases held at the true ICs, the
# power-spectrum likelihood with the noise-only fiducial covariance (data normalised by the model's mean), through the full forward.
# 4 chains x OM_PK_NTRAJ trajectories (L 5), step adapted over the first OM_PK_NADAPT, samples saved every 25 trajectories.
#   sbatch omega_pkfix_chains_1node.sbatch s3|heft [NTRAJ=600] [NADAPT=100]
set -uo pipefail
TR=$1; NT=${2:-600}; NA=${3:-100}
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
case $TR in
  s3)   X="OM_TRACER=s3 OM_PAINT_CHUNK=1048576 OM_PACK_CACHE=16"; FID=$R/omega_pkfid_per128s3x.npz; TAG=pkfixL_per128s3x;;
  heft) X="OM_TRACER=heft OM_PACK_CACHE=16"; FID=$R/omega_pkfid_per128heftx.npz; TAG=pkfixL_per128heftx;;
  *) echo "s3|heft"; exit 1;;
esac
[ -s $FID ] || { echo "missing $FID (run omega_hmc_open.py pkfid first)"; exit 1; }
V="OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_PARAM=whitened OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 $X \
   OM_LIK_PK=1 OM_PK_KMAX=0.4 OM_PK_FID=$FID OM_LO=0.1 OM_HI=0.7 OM_TAG=$TAG OM_PK_GRID=21 OM_NLEAP=5 OM_PK_NTRAJ=$NT OM_PK_NADAPT=$NA"
echo "job $SLURM_JOB_ID: tracer $TR tag $TAG ntraj $NT nadapt $NA on $SLURM_JOB_NODELIST $(date)"
srun --ntasks=4 --ntasks-per-node=4 --gpus-per-node=4 --cpu-bind=cores --kill-on-bad-exit=0 bash -c "
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:\$PATH JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
         XLA_PYTHON_CLIENT_ALLOCATOR=platform CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
  cd /global/u1/c/cjacobus/LocalPM/investigations
  env $V OM_CHAIN=\$SLURM_PROCID python omega_hmc_open.py pkchain > $L/omega-$TAG-chain\$SLURM_PROCID.out 2>&1"
echo "job $SLURM_JOB_ID done $(date)"
