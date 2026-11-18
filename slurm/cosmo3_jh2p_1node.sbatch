#!/bin/bash
#SBATCH --job-name=hyppm-jh2p
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 01:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jh2p-%j.out
# SAMPLING_RESULTS 9.140: the TWO-PHASE joint HMC with the banded Student-t noise table (MU_J_NOISE=tabt) and the Abacus-refit HEFT coefficient prior
# (MU_J_PRIOR_TAB=1). One chain per GPU, tags b0..b3, resumable: chain short jobs with  sbatch --dependency=afterany:<prev>  (never two at once per XRUN).
#   phase 1 (trajectories 0..NP1-1): theta + b1 only, coefficients at the prior mean, step adapted over the first 45
#   phase 2 (from NP1):              c_delta2, c_s2, c_lap released at their expansion point (y padded with zeros), step adapted until trajectory NW2,
#                                    coefficient box +-30 prior sd (the Gaussian prior, not the wall, confines them)
# A chain is in phase 1 while its saved state has 4 parameters and fewer than NP1 trajectories; the phase is read from the state, not from the job.
# REQUIRES the response MAPs + masses of cosmo3_jhx_1node.sbatch stages 1-2 in $PSCRATCH/hyppm_runs/cosmo3_muse_<XRUN>/jhmc (cal2.json), 7 free parameters.
# env: XRUN, DATA (external npz; unset = the self-mock, drawn with the table's noise), TAB (noise table, default noise_tab/tab_final.npz), NP1 (70), NW2 (110).
#   self-mock:      sbatch --export=ALL,XRUN=jh128t_k03 slurm/cosmo3_jh2p_1node.sbatch
#   Abacus ph3001:  sbatch --export=ALL,XRUN=jhaba3001t_k03,DATA=$PSCRATCH/hyppm_runs/cosmo3_sbi_aba128/sim_03001.npz slurm/cosmo3_jh2p_1node.sbatch
#   white control:  ... XRUN=jhaba3001w_k03,TAB=$PSCRATCH/hyppm_runs/noise_tab/tab_white.npz,DATA=...
# Check: python investigations/cosmo3_jh2p_check.py <XRUN>   (expectations in SAMPLING_RESULTS 9.140)
set -uo pipefail
: "${XRUN:?XRUN}"; export XRUN DATA=${DATA:-} TAB=${TAB:-/pscratch/sd/c/cjacobus/hyppm_runs/noise_tab/tab_final.npz} NP1=${NP1:-70} NW2=${NW2:-110}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): run $XRUN data ${DATA:-self-mock} table $TAB"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 5400 ))
export JEND=$(( END_TS - 420 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh >/dev/null 2>&1
  R=/pscratch/sd/c/cjacobus/hyppm_runs; JD=$R/cosmo3_muse_$XRUN/jhmc; L=$R/jh128_logs; [ -f $JD/cal2.json ] || { echo "no masses in $JD: run cosmo3_jhx_1node.sbatch stages 1-2 first"; exit 1; }
  export MU_RUN=$XRUN MU_J_NOISE=tabt MU_J_NOISE_TAB=$TAB MU_J_PRIOR_TAB=1 MU_J_PRIOR_BOXSD=30 MU_J_B=1 MU_J_INT=split MU_J_CAL2=1 MU_J_RESUME=1 MU_J_START=warm MU_J_LJIT=1 MU_J_L=24 OM_END_TIME=$JEND
  [ -n "$DATA" ] && export MU_J_DATA=$DATA || export MU_J_NOISE_SIM=1
  Y0=("1.0,-1.2,1.2,0.8" "-1.0,1.2,-1.2,-0.8" "0.5,-0.6,0.7,-1.0" "-0.5,0.6,-0.7,1.0"); S0=700; [ -n "$DATA" ] && S0=800
  left() { python -c "
import numpy as np, os
f = \"$JD/state_b$1.npz\"
if not os.path.exists(f): print($NP1)
else:
    z = np.load(f); print(max($NP1 - int(z[\"n\"]), 0) if len(z[\"y\"]) == 4 else 0)"; }
  one() {   # one chain: the rest of phase 1 (if any), then phase 2 until the end of the job
    i=$1; export CUDA_VISIBLE_DEVICES=$i MU_J_TAG=b$i MU_J_SEED=$(( S0 + i )); n1=$(left $i); echo "b$i: $n1 phase-1 trajectories left"
    [ "$n1" -gt 0 ] && MU_FREE=0,1,2,3 MU_J_SD=0.0086,0.098,0.031,0.027 MU_J_Y0=${Y0[$i]} MU_J_EPS=0.03 MU_J_WARM=45 MU_J_NT=$n1 python cosmo3_muse.py jhmc >> $L/${XRUN}_b$i.log 2>&1
    [ "$(left $i)" = 0 ] && MU_FREE=0,1,2,3,4,5,6 MU_J_SD=0.0086,0.098,0.031,0.027,0.012,0.035,0.38 MU_J_WARM=$NW2 MU_J_NT=1000000 python cosmo3_muse.py jhmc >> $L/${XRUN}_b$i.log 2>&1
  }
  for i in 0 1 2 3; do one $i & done; wait
  python cosmo3_jh2p_check.py $XRUN'
echo "done $(date)"
