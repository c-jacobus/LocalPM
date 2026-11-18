#!/bin/bash
#SBATCH --job-name=hyppm-restime
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -c 32
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/heft-restime-%j.out
# SAMPLING_RESULTS 9.116: cycle time of ONE resolution configuration (user rule: timing jobs = < 30 min debug-QOS jobs, one arm per job).
# N = particles per 500 Mpc/h box (2N per Gpc), NP steps, MF force mesh; reversible adjoint (OM_REVERSIBLE=1, the production gradient).
#   N=128 NP=4 MF=1 sbatch slurm/heft_res_time_debug.sbatch
set -uo pipefail
echo "job $SLURM_JOB_ID N $N NP $NP MF $MF node $SLURM_JOB_NODELIST $(date)"
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh heft >/dev/null
RC_TIME=1 OM_REVERSIBLE=1 OM_MF=$MF OM_RES=$N OM_NC=$N OM_NP=$NP OM_VIR_RCELLS=$(python -c "print(4*256/$N)") python heft_res_convergence.py 2>&1 | grep -E "resconv-time|rror|Trace"
echo "done $(date)"
