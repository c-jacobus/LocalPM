#!/bin/bash
#SBATCH --job-name=hyppm-c3-calprior
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-calprior-%j.out
# SAMPLING_RESULTS 9.70, job 1a + 1b (the 9.69 list, item 1 (i)): is the 3-D sampler's TARGET right where no likelihood is involved?
#  1a  the exact prior check (cosmo3_prior_stein.py, 9.61) at 256^3 with the production A_K files: HEFT (EH, the mock5 chains' map), HEFT (CAMB), S3 (CAMB,
#      the s3 field chains' map); 12 theta points x PT_N draws; PASS = per-parameter rms z ~ 1 and no |z| > 3.5 of 36 (GPU 0, ~20 min each, sequential)
#  1b  prior-only chains on a 64^3 / 125 Mpc/h box (same dx; A_K mapped by |k| from the 256^3 files, fisher_map_k.py), UNIT phase mass, measured theta mass,
#      4 chains: 0, 1 EH; 2, 3 CAMB; the theta marginal must be the flat box: cosmo3_prior_test.py at the end (PASS: ESS >= 500 per parameter, chi^2 and KS p > 0.01)
# Everything resumes from state.npz under the same tags if resubmitted.
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 6*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END='$END'
  P64="OM_RES=64 OM_BOX=125.0 OM_NC=64 OM_PARAM=partial OM_PRIOR_ONLY=1 C3_UNIT_K=1 C3_MASS_FLOOR=3 C3_MASS_AT=25,50 C3_ADAPT=100 OM_NLEAP=50 OM_EPS0=0.03 OM_EPS_MAX=0.3 C3_START_TRUE=1 C3_SAVE_EVERY=200 C3_SNAP_EVERY=100000000 OM_SEED=5 OM_NOISE_SEED=12350 OM_END_TIME=$END"
  # GPU 0: the three exact prior checks at 256^3, then chain 0 of 1b
  ( source abacus_heft_chain_env.sh
    CUDA_VISIBLE_DEVICES=0 OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_PRIOR_ONLY=1 OM_SEED=5 OM_NOISE_SEED=12350 PT_N=1024 PT_OUT=$L/cosmo3_prior_stein_heft256_eh.json python cosmo3_prior_stein.py > $L/cosmo3-prior-stein-heft256-eh.out 2>&1
    CUDA_VISIBLE_DEVICES=0 OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_PRIOR_ONLY=1 OM_SEED=5 OM_NOISE_SEED=12350 C3_CAMB=$R/cosmo3_pk_sat/camb_table.npz PT_N=1024 PT_OUT=$L/cosmo3_prior_stein_heft256_camb.json python cosmo3_prior_stein.py > $L/cosmo3-prior-stein-heft256-camb.out 2>&1
    ( source cosmo3_s3_env.sh; CUDA_VISIBLE_DEVICES=0 OM_PRIOR_ONLY=1 OM_SEED=5 OM_NOISE_SEED=12350 PT_N=1024 PT_OUT=$L/cosmo3_prior_stein_s3_256_camb.json python cosmo3_prior_stein.py > $L/cosmo3-prior-stein-s3-256-camb.out 2>&1 )
    CUDA_VISIBLE_DEVICES=0 env $P64 OM_FISHER=$R/omega_fisher_per64_heft_abacus_g3_from256.npy OM_TAG=prior64 OM_CHAIN=0 python cosmo3.py run >> $L/cosmo3-prior64-chain0.out 2>&1 ) &
  ( source abacus_heft_chain_env.sh
    CUDA_VISIBLE_DEVICES=1 env $P64 OM_FISHER=$R/omega_fisher_per64_heft_abacus_g3_from256.npy OM_TAG=prior64 OM_CHAIN=1 python cosmo3.py run >> $L/cosmo3-prior64-chain1.out 2>&1 ) &
  for C in 2 3; do
  ( source abacus_heft_chain_env.sh
    CUDA_VISIBLE_DEVICES=$C env $P64 OM_FISHER=$R/omega_fisher_per64_heft_abacus_g3_from256.npy C3_CAMB=$R/cosmo3_pk_sat/camb_table.npz OM_TAG=prior64camb OM_CHAIN=$C python cosmo3.py run >> $L/cosmo3-prior64camb-chain$C.out 2>&1 ) &
  done
  wait
  source abacus_heft_chain_env.sh
  JAX_PLATFORMS=cpu python cosmo3_prior_test.py prior64 0.08 0.25 0.5 0.9 > $L/cosmo3-prior64-test.out 2>&1
  JAX_PLATFORMS=cpu python cosmo3_prior_test.py prior64camb 0.086 0.234 0.541 0.859 > $L/cosmo3-prior64camb-test.out 2>&1
  tail -n 8 $L/cosmo3-prior64-test.out $L/cosmo3-prior64camb-test.out; tail -n 2 $L/cosmo3-prior-stein-*.out'
echo "done $(date)"
