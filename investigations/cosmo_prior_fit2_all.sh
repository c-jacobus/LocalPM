#!/bin/bash
cd /global/u1/c/cjacobus/LocalPM/investigations; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
for NAME in $(cat $R/calib.txt); do for k in 0.3 0.2; do python3 cosmo_prior_fit2.py $NAME $k >> ../results/cosmo-prior-fits2.out 2>&1 & done; done; wait; date
