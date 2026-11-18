#!/bin/bash
#SBATCH --job-name=hyppm-sbi-r2
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 03:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-sbi-r2-%j.out
# SAMPLING_RESULTS 9.120: the targeted second round of the score-compression SBI (cosmo3_sbi_round2.py), every observation of a prep file through
# investigations/cosmo3_sbi_round2_run.sh (simulate at the proposal, compress the observation and the simulations at the re-centred fiducial).
# RESUMABLE: picks up whatever an earlier run left. Do NOT run two at once on the same TAG (the simulation temp files would collide).
#   sbatch --export=ALL,TAG=r2a,PREP=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_x128_np2/r2a_prep.txt slurm/cosmo3_sbi_round2_1node.sbatch
# env: TAG, PREP (lines "k sim p0 ..." from `cosmo3_sbi_round2.py prep`), N (300), RES (128), SRCBANK (g128_k03), R2_CHECK (20,40,80).
set -uo pipefail
: "${TAG:?TAG}" "${PREP:?PREP}"; export N=${N:-300} RES=${RES:-128} SRCBANK=${SRCBANK:-g128_k03}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): tag $TAG prep $PREP N $N RES $RES"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 3*3600 ))
export END=$(( END_TS - 420 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  cd /global/u1/c/cjacobus/LocalPM/investigations
  while read k sim p0 rest; do ./cosmo3_sbi_round2_run.sh $TAG $k $sim $p0 $(( k % 4 )) $N $END & done < $PREP; wait
  for d in /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_${TAG}_[0-9]; do echo $d $(ls $d | grep -c "^t_"); done'
echo "done $(date)"
