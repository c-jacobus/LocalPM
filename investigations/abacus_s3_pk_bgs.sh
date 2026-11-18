#!/bin/bash
# SAMPLING_RESULTS 9.43: the same S3 P(k) test on the central-dominated Abacus HOD: calibration, sims, self-mocks on one GPU ($1), then CPU inference
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source abacus_s3_pk_env.sh
export OM_SBI_TAG=s3_abacusbgs_r256_b500 OM_ABA_HOD=bgs
L=../results/omega-pksbi-abacusbgs
CUDA_VISIBLE_DEVICES=$1 python omega_pk_sbi_bias.py abacal > $L-abacal.out 2>&1 || exit 1
CUDA_VISIBLE_DEVICES=$1 python omega_pk_sbi_bias.py sims 0 1 > $L-sims.out 2>&1 || exit 1
CUDA_VISIBLE_DEVICES=$1 OM_SBI_NMOCK=8 python omega_pk_sbi_bias.py mocks > $L-mocks.out 2>&1 || exit 1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for b in 3001 3003 3005 3009 3012 3013 3014 m0 m1 m2 m3 m4 m5 m6 m7; do python omega_pk_sbi_bias.py infer $b phys > $L-infer-$b.out 2>&1 & done
for b in 3001 3003 3005 3009 3012 3013 3014; do OM_SBI_KCUT=0.3 python omega_pk_sbi_bias.py infer $b phys > $L-infer-$b-k0.3.out 2>&1 & done
wait
echo done > $L-finished.out
