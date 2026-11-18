#!/bin/bash
# SAMPLING_RESULTS 9.85: in-loop PGD strength g scanned (0.3 / 0.9 / 1.2; 0.6 = heft_virial_mf1_pgdlf) -- redshift-space theta pass with the
# best-practice widths + references, and the real-space control, per g. One g at a time, three workers.
cd /global/u1/c/cjacobus/LocalPM/investigations; source heft_virial_env.sh
export OM_MF=1 OM_PGDL=f HV_ALLV=1 HV_EXTRA=1 HV_BEXT=1 HV_D0S=80 HV_D0B=15,30,50 HV_THETA="$(cat heft_virial_theta_points.txt)"
V="none,mix_s10_f0.2,k951_free,thr_d90_a0.6,thr_d90_a0.75,thr_d90_a0.9,thrb_d30_a1.05,thrb_d30_a1.2,thrb_d30_a1.35"
for g in 0.3 0.9 1.2; do
  export OM_PGDL_A=$g HV_TAG=_mf1_pgdlf_g$g
  for pass in theta real; do
    export HV_PASS=$pass HV_VARIANTS=$([ $pass = real ] && echo none || echo $V)
    for w in 0 1 2; do python heft_virial_profile.py run $w 3 > ../results/heft-virial-$pass$HV_TAG-w$w.out 2>&1 & done; wait
    echo "g $g $pass done $(date +%T)"
  done
done
