#!/bin/bash
# 9.85: the `best` analysis for one g tag at k_max 0.2 / 0.3, redshift and real space, with g = 0.6's variance factors (common across g)
cd /global/u1/c/cjacobus/LocalPM/investigations; source heft_virial_env.sh; g=$1; export HV_TAG=_mf1_pgdlf_g$g
for k in 0.2 0.3; do
  VFR=$([ $k = 0.2 ] && echo 1.518 || echo 1.962); VFL=$([ $k = 0.2 ] && echo 1.105 || echo 1.304)
  (HV_VF=$VFR JAX_PLATFORMS=cpu python heft_virial_analyse.py best $k > ../results/heft-virial-best-k${k}${HV_TAG}.out 2>&1) &
  (HV_VF=$VFL HV_TPASS=real JAX_PLATFORMS=cpu python heft_virial_analyse.py best $k > ../results/heft-virial-best-k${k}${HV_TAG}_real.out 2>&1) &
done; wait; echo "g $g analysed $(date +%T)"
