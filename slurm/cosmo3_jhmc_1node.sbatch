#!/bin/bash
#SBATCH --job-name=hyppm-jhmc
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-jhmc-%j.out
# SAMPLING_RESULTS 9.108: EXACT joint HMC over (theta + b1, phases) on the k <= 0.3 self-mock (cosmo3_muse.py jhmc), one chain per GPU,
# RESUMABLE (state_<tag>.npz + chain_<tag>.json in $R/cosmo3_muse_jhmc_k03/jhmc; the data MAPs map_*.npz and the measured masses cal.json
# must already be there). Chain short jobs with  sbatch --dependency=afterany:<prev> slurm/cosmo3_jhmc_1node.sbatch
# 9.110 configuration (since 2026-11-10 evening): split (Gaussian-exact) integrator, smooth FoG threshold (OM_VIR_SMOOTH 1.5), (k, mu) mass;
# chains s_shift1-3 (MAP shift) and s_plain (control) = JHMC_SET a (default); JHMC_SET=b: s_shift4-7. The 9.108 leapfrog / hard-threshold chains (n_*, h_*, m_*) sample a different model.
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 2*3600 ))   # the job's own end (any -t)
export JHMC_END=$(( END_TS - 420 )); echo "chains stop at $(date -d @$JHMC_END)"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_muse_env.sh
  export OM_BM_SD=5,0.2,0.1,0.1,0.5 MU_RUN=jhmc_k03 OM_LIK_KMASK=0.3 MU_FREE=0,1,2,3 MU_PRE=masked OM_END_TIME=$JHMC_END MU_J_RESUME=1 \
         MU_P0=0.14302696453119998,3.0366466285505247,0.6736,1.2222309084468395,0.47837,-0.10194,-2.00395 MU_J_EPS=0.06 MU_J_L=24 MU_J_WARM=20 MU_J_NT=100000 MU_J_CAL2=1 MU_J_INT=split OM_VIR_SMOOTH=1.5 MU_J_EPS_PIN=0.06
  run() { g=$1; tag=$2; shift 2; env CUDA_VISIBLE_DEVICES=$g MU_J_TAG=$tag "$@" python cosmo3_muse.py jhmc >> ../results/cosmo3-muse-jhmc-k03-$tag.out 2>&1; }
  if [ "${JHMC_SET:-a}" = b ]; then                 # set b: the chains started on the interactive node 2026-11-10 22:15 (9.113)
    for i in 4 5 6 7; do run $((i - 4)) s_shift$i MU_J_B=1 MU_J_SEED=$((100 + i)) & sleep 5; done
  else                                              # set a (default)
    run 0 s_shift1 MU_J_B=1 MU_J_SEED=101 & sleep 5
    run 1 s_shift2 MU_J_B=1 MU_J_SEED=102 & sleep 5
    run 2 s_shift3 MU_J_B=1 MU_J_SEED=103 & sleep 5
    run 3 s_plain  MU_J_B=0 MU_J_SEED=104 &
  fi
  wait'
echo "done $(date)"
