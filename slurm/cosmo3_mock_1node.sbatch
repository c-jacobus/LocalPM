#!/bin/bash
#SBATCH --job-name=hyppm-cosmo3-mock
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-mock-%j.out
# SAMPLING_RESULTS 9.46 (user 2026-10-31: "submit jobs to take up the self-truth trajectories"): the (omega_m, ln A_s, h) chains on the HEFT self-mock (seed 5, Abacus c000 cosmology, z = 0.2), where the truth is
# known. Chains 0, 1 (WF-CR from Omega_m 0.27, 0.36) resume state.npz from the interactive node; chains 2, 3 are new truth-free starts (0.30, 0.34: anneal + hold); the prior-only chain resumes on GPU 3's spare memory.
# One srun task starting the processes (the 1-node per-task GPU binding fails: 9.35).
set -uo pipefail
END=$(( $(date +%s) + 6 * 3600 - 600 ))
echo "job $SLURM_JOB_ID: end $(date -d @$END) node $SLURM_JOB_NODELIST"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations
  source abacus_heft_chain_env.sh
  R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END='$END'
  export OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_NLEAP=10 OM_END_TIME=$END OM_EPS_MAX=0.1 C3_MASS_FLOOR=3 OM_SEED=5 OM_NOISE_SEED=12350
  OM0=(0.27 0.36 0.30 0.34)
  for C in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$C OM_START_OM=${OM0[$C]} OM_ANNEAL=4:20 C3_HOLD=150 OM_TAG=mock5 OM_CHAIN=$C python cosmo3.py run >> $L/cosmo3-mock5-chain$C.out 2>&1 & done
  CUDA_VISIBLE_DEVICES=3 C3_MASS_FLOOR=100 OM_PRIOR_ONLY=1 C3_UNIT_MASS=1 C3_ADAPT=100 OM_TAG=prioronly OM_CHAIN=0 python cosmo3.py run >> $L/cosmo3-prioronly-chain0.out 2>&1 &
  wait'
echo "job $SLURM_JOB_ID done $(date)"
