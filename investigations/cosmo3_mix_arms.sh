#!/bin/bash
# SAMPLING_RESULTS 9.91 theta-mixing test: arms warm-started from copies of the burned-in ph3000 free-phase state, run in sequence, ARM_MIN minutes each.
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_sbc_env.sh; NODE_END=$(cat $R/cosmo3_dm/node_end_time); ARM_MIN=${ARM_MIN:-60}
for spec in "ctl:" "L30:OM_NLEAP=30" "m01:C3_TMASS_SCALE=0.1" "m003:C3_TMASS_SCALE=0.03"; do
  a=${spec%%:*}; ex=${spec#*:}; E=$(( $(date +%s) + ARM_MIN * 60 )); [ $E -gt $NODE_END ] && E=$NODE_END
  [ $(date +%s) -ge $NODE_END ] && break
  echo "arm $a ($ex) until $(date -d @$E)"
  env $ex CUDA_VISIBLE_DEVICES=0 OM_DATA_FILE=$R/cosmo3_dm/sbc_data_ph3000.npz OM_TAG=mix_ph3000_$a OM_CHAIN=0 OM_END_TIME=$E python cosmo3.py run >> ../results/cosmo3-mix-ph3000-$a.out 2>&1
done
