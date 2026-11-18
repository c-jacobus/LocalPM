#!/bin/bash
#SBATCH --job-name=hyppm-c3-score
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-score-%j.out
# SAMPLING_RESULTS 9.70, job 1c (the 9.69 list, item 1 (ii)-(iii)): the marginal SCORE of theta = (omega_m, ln A_s, h) at FIXED nodes on the HEFT self-mock
# (seed 5, the exact data of the 9.56-9.60 chains: EH, 500 Mpc/h 256^3, coefficients marginalised, level-3 pyramid), the 9.33 instrument generalised
# to theta: each GPU runs cosmo3.py with theta HELD at a node (C3_HOLD >= 1e6, C3_THETA_SHIFT) from a WF-CR start + the coarse-to-fine anneal, and
# records dU/dtheta per trajectory. Read with cosmo3_score_analyze.py (burn-in by the k < 0.1 Stein gate; the node fit gives the marginal's mode).
#   SET A: the truth, omega_m +0.008, ln A +0.1, h +0.025      SET B: omega_m -0.008, ln A -0.1, h -0.025, the truth again (chain 1: an independent repeat)
#   SET S: the truth node on four more self-mocks (seeds 6-9): the mean score over mocks must be 0 (the score identity over data = calibration)
# Resumable under the same tags: resubmit the same SET to continue.
set -uo pipefail
SET=${SET:-A}
echo "job $SLURM_JOB_ID set $SET node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 6*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source abacus_heft_chain_env.sh
  R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END='$END'; SET='$SET'
  export OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_NLEAP=10 OM_END_TIME=$END OM_EPS_MAX=0.1 C3_MASS_FLOOR=3
  export OM_ANNEAL=4:15,3:25 C3_HOLD=1000000 C3_ADAPT=200 C3_SNAP_EVERY=50 C3_SAVE_EVERY=5
  case $SET in
    A) TAGS=(score5_t score5_omp score5_lnAp score5_hp); SH=(0,0,0 0.008,0,0 0,0.1,0 0,0,0.025); OM0=(0.31522 0.33286 0.31522 0.29307); CH=(0 0 0 0); SEEDS=(5 5 5 5) ;;
    B) TAGS=(score5_omm score5_lnAm score5_hm score5_t); SH=(-0.008,0,0 0,-0.1,0 0,0,-0.025 0,0,0); OM0=(0.29759 0.31522 0.34000 0.31522); CH=(0 0 0 1); SEEDS=(5 5 5 5) ;;
    S) TAGS=(score_s6 score_s7 score_s8 score_s9); SH=(0,0,0 0,0,0 0,0,0 0,0,0); OM0=(0.31522 0.31522 0.31522 0.31522); CH=(0 0 0 0); SEEDS=(6 7 8 9) ;;
  esac
  for G in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$G OM_SEED=${SEEDS[$G]} OM_NOISE_SEED=$((12345 + SEEDS[$G])) OM_START_OM=${OM0[$G]} C3_THETA_SHIFT=${SH[$G]} OM_TAG=${TAGS[$G]} OM_CHAIN=${CH[$G]} \
      python cosmo3.py run >> $L/cosmo3-${TAGS[$G]}-chain${CH[$G]}.out 2>&1 &
  done
  wait
  SA_TRUTH=0.14303,2.98432,0.6736 python cosmo3_score_analyze.py $L/cosmo3_score_set$SET.json ${TAGS[@]} 2>&1 | tail -n 12'
echo "done $(date)"
