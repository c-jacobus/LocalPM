#!/bin/bash
# SAMPLING_RESULTS 9.90: second, re-centred theta design for boxes whose first-pass posterior touches the design box (frac_near_edge > 1%).
# args: worker nworkers  (reads results/cosmo3_gal_pkcomp.json)
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh heft >/dev/null; W=$1; NW=$2; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
python -c "
import json; d=json.load(open('/global/u1/c/cjacobus/LocalPM/results/cosmo3_gal_pkcomp.json'))
for b,r in sorted(d.items()):
    if b[0]!='_' and r['frac_near_edge']>0.01 and '_rc' not in r['design']: print(b, ','.join(f'{r[\"mean\"][k]:.5f}' for k in ('omega_m','lnA','h')))
" | awk -v w=$W -v nw=$NW 'NR % nw == w' | while read P C; do
  [ -f $R/pkcomp_heftthr_heftthr_k0.3_ph${P}_rc.npz ] && continue
  DM_PH=$P DM_KMAX=0.3 DM_CENTER=$C DM_TAG=_rc DM_DESIGN=$R/pkcomp_design_u.npz python cosmo3_dm_fixed.py pkdesign 2>&1 | grep -E "pkdesign\] ->|Error|Trace"
done
