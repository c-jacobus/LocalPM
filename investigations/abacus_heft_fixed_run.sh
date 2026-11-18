#!/bin/bash
# SAMPLING_RESULTS 9.44: HEFT on the Abacus boxes at the true phases, one GPU ($1), IC amplitude divisor ($2)
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source abacus_s3_pk_env.sh
export OM_TRACER=heft OM_FS=0 OM_ABA_AMP=$2 CUDA_VISIBLE_DEVICES=$1
L=../results/abacus-heft-fixed-a$2
python abacus_heft_fixed.py build > $L-build.out 2>&1 || exit 1
JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python abacus_heft_fixed.py fit > $L-fit.out 2>&1
