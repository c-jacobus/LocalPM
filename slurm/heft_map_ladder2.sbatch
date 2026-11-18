#!/bin/bash
#SBATCH --job-name=hyppm-mapladder2
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/heft-mapladder2-%j.out
# SAMPLING_RESULTS 9.117 (user, 2026-11-12: "anneal the timesteps once at 512 ... get most of the way to full 512 2x via 512 1x with 4 steps ... only run
# the highest resolution for order 50 its"): phase-MAP ladder 128/Gpc 1x/2 (k<=0.08) -> 256/Gpc 1x/4 (k<=0.15) -> 512/Gpc 1x/4 (k<=0.3) -> 512 1x/8 (k<=0.4)
# -> 512 2x/8 (k<=0.4) -> TARGET 512 2x/12 (k<=0.4), 50 its. ph3001 data cut per grid (heft_res_cycle.py prep), truth theta, coefficients held.
# Uses the Lustre-failure import overlay (LocalPM/.pyfix) for the LagrangianCA env.
set -uo pipefail
D=/pscratch/sd/c/cjacobus/hyppm_runs/heft_mapladder2
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_sbc_env.sh >/dev/null
export PYTHONPATH=/global/u1/c/cjacobus/LocalPM/.pyfix${PYTHONPATH:+:$PYTHONPATH} PYTHONPYCACHEPREFIX=/tmp/$USER-pycache-$SLURM_JOB_ID OM_REVERSIBLE=1 CUDA_VISIBLE_DEVICES=0
unset OM_PARAM OM_FISHER
rung() { N=$1; MF=$2; NP=$3; K=$4; IT=$5; IN=$6; OUT=$7; SN=$8; a=$(date +%s)
  OM_DATA_FILE=$D/cycdata_N$N.npz OM_RES=$N OM_NC=$N OM_NP=$NP OM_MF=$MF OM_VIR_RCELLS=$(python -c "print(4*256/$N)") LD_KMAX=$K LD_ITERS=$IT LD_IN=$IN LD_OUT=$OUT LD_SNAP=$SN \
    python heft_map_ladder.py 2>&1 | grep --line-buffered -E "ladder\]|lbfgs|rror|Trace"
  echo "rung N $N x$MF NP $NP k $K its $IT wall $(( $(date +%s) - a )) s exit ${PIPESTATUS[0]}"; }
rung 64 1 2 0.08 40 "" $D/A1.npz 0
rung 128 1 4 0.15 40 $D/A1.npz $D/A2.npz 0
rung 256 1 4 0.30 100 $D/A2.npz $D/A3.npz 0
rung 256 1 8 0.40 60 $D/A3.npz $D/A4.npz 0
rung 256 2 8 0.40 30 $D/A4.npz $D/A5.npz 0
rung 256 2 12 0.40 50 $D/A5.npz $D/A6.npz 25
echo "done $(date)"
