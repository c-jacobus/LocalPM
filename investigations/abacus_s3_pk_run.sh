#!/bin/bash
# SAMPLING_RESULTS 9.43: S3 P(k) on the Abacus HOD boxes: calibration, then the sims grid, on one GPU ($1)
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source abacus_s3_pk_env.sh
export CUDA_VISIBLE_DEVICES=$1
python omega_pk_sbi_bias.py abacal > ../results/omega-pksbi-abacus-abacal.out 2>&1 || exit 1
python omega_pk_sbi_bias.py sims 0 1 > ../results/omega-pksbi-abacus-sims.out 2>&1
