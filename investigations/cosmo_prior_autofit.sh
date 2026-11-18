#!/bin/bash
# fit each calibration cosmology at both k_max as soon as its box and sims exist
cd /global/u1/c/cjacobus/LocalPM/investigations; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
for round in $(seq 1 400); do
  n=0
  for NAME in $(cat $R/list_all.txt); do
    [ -f $R/boxes/$NAME.npz ] || continue; [ $(ls $R/sims/${NAME}_w?.npz 2>/dev/null | wc -l) -ge 4 ] || continue
    for k in 0.3 0.2; do
      F=../results/cosmo_prior_fit_${NAME}_k$k.json
      [ -f $F ] && continue; [ -f $F.lock ] && continue; touch $F.lock
      ( python3 cosmo_prior_fit.py $NAME $k >> ../results/cosmo-prior-fits.out 2>&1; rm -f $F.lock ) &
      n=$((n+1))
    done
  done
  wait
  [ $(ls ../results/cosmo_prior_fit_*_k0.3.json 2>/dev/null | wc -l) -ge $(wc -l < $R/list_all.txt) ] && break
  sleep 60
done
