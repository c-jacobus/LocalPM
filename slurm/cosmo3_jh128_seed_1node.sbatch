#!/bin/bash
#SBATCH --job-name=hyppm-jh128s
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jh128s-%j.out
# SAMPLING_RESULTS 9.133: CALIBRATION of the 128^3 joint HMC (9.132) -- the whole pipeline on ANOTHER self-mock (data seed SEED at the SBI fiducial),
# truth-free, one job per seed:  sbatch --export=ALL,SEED=1001 slurm/cosmo3_jh128_seed_1node.sbatch   (run dir cosmo3_muse_jh128_s<SEED>_k03).
#   1. response MAPs (jmap: base + 8, 400 its each, COLD start from zero), 9 processes over the 4 GPUs;
#   2. the measured masses cal.json / cal2.json copied from the seed-1000 run (same model; only the theta mass Hy is data-dependent);
#   3. 4 chains (one per GPU), dispersed starts, warm draw: 90 burn-in trajectories of 24 steps, then 192-step trajectories (jittered, eps 0.06) to the end.
# Resubmitting the same SEED resumes step 3's long chains (steps 1-2 are skipped when their files exist).
set -uo pipefail
: "${SEED:?SEED}"; export SEED
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date) seed $SEED"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 9000 ))
export JEND=$(( END_TS - 480 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh
  R=/pscratch/sd/c/cjacobus/hyppm_runs; export MU_RUN=jh128_s${SEED}_k03 MU_J_DSEED=$SEED MU_J_S0=$R/cosmo3_sbi_jh128/s0_zero.npy; JD=$R/cosmo3_muse_${MU_RUN}/jhmc; L=$R/jh128_logs; mkdir -p $JD $L
  [ -f $MU_J_S0 ] || python -c "import numpy as np; np.save(\"$MU_J_S0\", np.zeros((128, 128, 128)))"
  if [ ! -f $JD/map_m3.npz ]; then for w in 0 1 2 3 4 5 6 7 8; do CUDA_VISIBLE_DEVICES=$(( w % 4 )) python cosmo3_muse.py jmap > $L/s${SEED}_jmap$w.log 2>&1 & sleep 3; done; wait; fi
  ls $JD | grep -c "map_.*npz"
  [ -f $JD/cal.json ] || cp $R/cosmo3_muse_jh128_k03/jhmc/cal.json $R/cosmo3_muse_jh128_k03/jhmc/cal2.json $JD/
  export MU_J_B=1 MU_J_INT=split MU_J_CAL2=1 MU_J_RESUME=1 MU_J_START=warm MU_J_LJIT=1
  Y0=("1.0,-1.2,1.2,0.8" "-1.0,1.2,-1.2,-0.8" "0.5,-0.6,0.7,-1.0" "-0.5,0.6,-0.7,1.0")
  if [ ! -f $JD/chain_s${SEED}_d.json ] || [ "$(python -c "import json; print(len(json.load(open(\"$JD/chain_s${SEED}_a.json\"))[\"rec\"]))" 2>/dev/null || echo 0)" -lt 90 ]; then
    for g in 0 1 2 3; do t=s${SEED}_$(echo a b c d | cut -d" " -f$((g + 1))); CUDA_VISIBLE_DEVICES=$g MU_J_TAG=$t MU_J_Y0=${Y0[$g]} MU_J_L=24 MU_J_EPS=0.06 MU_J_WARM=40 MU_J_NT=90 MU_J_SEED=$(( SEED * 10 + g )) OM_END_TIME=$JEND python cosmo3_muse.py jhmc >> $L/jhmc_$t.log 2>&1 & done; wait
  fi
  for g in 0 1 2 3; do t=s${SEED}_$(echo a b c d | cut -d" " -f$((g + 1))); CUDA_VISIBLE_DEVICES=$g MU_J_TAG=$t MU_J_L=192 MU_J_EPS_PIN=0.06 MU_J_WARM=0 MU_J_NT=100000 MU_J_SEED=$(( SEED * 10 + g )) OM_END_TIME=$JEND python cosmo3_muse.py jhmc >> $L/jhmc_$t.log 2>&1 & done; wait'
echo "done $(date)"
