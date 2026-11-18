#!/bin/bash
#SBATCH --job-name=hyppm-omega-s3
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-periodic-s3-%j.out
# SAMPLING_RESULTS.md 9.14 (user, 2026-10-23): joint (Omega_m, phases) chains with the S3 COLLAPSE TRACER on a small fully
# observed PERIODIC box (128^3, 250 Mpc/h, dx 1.953): the 9.11 recipe (whitened phases, likelihood CG shear frozen before
# release, level-2 Gaussian-pyramid likelihood, per-k mass 1 + F from THIS model's own level-2 Fisher, prior U[0.1, 0.7],
# reflection, auto hold) with the 9.13 TSC N-body + painting and the EXACT LOS FoG kernel (OM_FOG_KERNEL=exact, 7.49).
# S3 = the harness's ladder: 3 mass hats x central / satellite + O_1, satellite-rich coefficients (abacus_fog_forward_ph3001).
# 4 chains (one per GPU), prior-draw starts. CG 400 (the per192t shear solves were unconverged at 100). Resumable series:
# the first job validates (absolute checks, gradients, the S3 Fisher) and solves each chain's shear; later jobs resume.
#   sbatch omega_periodic_s3_1node.sbatch [TAG]
set -uo pipefail
TAG=${1:-per128s3x}; RES=128; CGI=400
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
END=$(( $(date +%s) + 4 * 3600 - 600 ))
FISH=$R/omega_fisher_per128_s3x_g2.npy
X="OM_TRACER=s3 OM_FOG_KERNEL=exact OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_PAINT_CHUNK=1048576 OM_PACK_CACHE=16"
echo "job $SLURM_JOB_ID: tag $TAG end $(date -d @$END) node $SLURM_JOB_NODELIST"
if [ ! -s $FISH ]; then
  srun --ntasks=1 --gpus=1 bash -c "export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:\$PATH JAX_ENABLE_X64=1 \
      XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform; cd /global/u1/c/cjacobus/LocalPM/investigations; \
      env OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_PARAM=whitened OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7 $X \
          OM_FISHER=$R/omega_fisher_per128_nb3p3_g2.npy OM_FISHER_OUT=$FISH OM_TAG=$TAG python omega_hmc_open.py validate" \
      > $L/omega-hmc-validate-$TAG.out 2>&1
  [ -s $FISH ] || { echo "validate failed: see $L/omega-hmc-validate-$TAG.out"; exit 1; }
fi
srun --ntasks=4 --ntasks-per-node=4 --gpus-per-node=4 --cpu-bind=cores --kill-on-bad-exit=0 \
     --export=ALL,OM_EXTRA="$X",OM_FISHER_FILE=$FISH,OM_EPS_MAX_RUN=0.1 \
     /global/u1/c/cjacobus/LocalPM/slurm/omega_periodic_chain.sh $RES $TAG $END $CGI
echo "job $SLURM_JOB_ID done"
