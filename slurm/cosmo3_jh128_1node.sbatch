#!/bin/bash
#SBATCH --job-name=hyppm-jh128
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jh128-%j.out
# SAMPLING_RESULTS 9.132: the 128^3 joint HMC over (theta + b1, phases) on the k <= 0.3 self-mock at the SBI fiducial (investigations/
# cosmo3_jh128_env.sh), RESUMING the eight truth-free chains (state_<tag>.npz + chain_<tag>.json in $PSCRATCH/hyppm_runs/cosmo3_muse_jh128_k03/jhmc;
# the response MAPs map_*.npz and cal.json / cal2.json must exist). Two chains per GPU: c24a / c24b = 24-step trajectories (control),
# l192a..f = 192-step trajectories, lengths jittered 0.5-1.5 x, step pinned at 0.06, split integrator, (k, mu) mass, MAP-shift coordinates.
# Chain short jobs:  sbatch --dependency=afterany:<prev> slurm/cosmo3_jh128_1node.sbatch.  Never run two at once (same state files).
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 2*3600 ))
export JEND=$(( END_TS - 480 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh
  export MU_J_B=1 MU_J_INT=split MU_J_CAL2=1 MU_J_RESUME=1 MU_J_START=warm MU_J_LJIT=1 MU_J_EPS_PIN=0.06 MU_J_WARM=0 MU_J_NT=100000 OM_END_TIME=$JEND
  run() { CUDA_VISIBLE_DEVICES=$1 MU_J_TAG=$2 MU_J_L=$3 MU_J_SEED=$4 python cosmo3_muse.py jhmc >> /pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs/jhmc_$2.log 2>&1 & }
  run 0 c24a 24 201; run 0 c24b 24 202; run 1 l192a 192 203; run 1 l192b 192 204; run 2 l192c 192 205; run 2 l192d 192 206; run 3 l192e 192 207; run 3 l192f 192 208
  wait'
echo "done $(date)"
