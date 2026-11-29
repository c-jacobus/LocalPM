#!/bin/bash
# FLUID_RESULTS sec 21: convert each downloaded CAMELS 1P snapshot to our mesh (camels_tng_bench truth) as soon as it is complete.
D=/pscratch/sd/c/cjacobus/ext_data/camels; R=/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng
P=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin/python
cd /global/u1/c/cjacobus/LocalPM/investigations
while true; do
  for c in TNG SIMBA Astrid; do for r in p1_0 p3_n2 p3_2 p4_n2 p4_2 p5_n2 p5_2 p6_n2 p6_2 p3_n1 p3_1 p4_n1 p4_1 p5_n1 p5_1 p6_n1 p6_1; do
    lc=$(echo $c | tr A-Z a-z); out=$R/truth_${lc}_1p_${r}.npz
    if [ ! -f $out ] && grep -q "ok ${c}_1P_${r}/snapshot_090" $D/dl_1p.log 2>/dev/null; then
      JAX_PLATFORMS=cpu $P -u camels_tng_bench.py truth ${c}_1P_${r} 2>&1 | grep "^\[truth" >> $R/truth_1p.log
    fi
  done; done
  grep -q DONE $D/dl_1p.log && [ $(ls $R/truth_*_1p_*.npz | wc -l) -ge 51 ] && break
  sleep 120
done
echo ALLDONE >> $R/truth_1p.log
