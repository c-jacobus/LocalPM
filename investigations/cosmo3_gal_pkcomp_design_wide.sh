#!/bin/bash
# SAMPLING_RESULTS 9.90: per-box HEFT component cross multipoles on the 80-point WIDE theta design (resumable). args: worker nworkers
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_gal_env.sh heft >/dev/null; W=$1; NW=$2; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm
BOXES=(3001 3013 3000 3002 3003 3004 3005 3007 3009 3011 3012 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040)
for i in "${!BOXES[@]}"; do
  [ $((i % NW)) -eq $W ] || continue; P=${BOXES[$i]}
  [ -f $R/pkcomp_heftthr_heftthr_k0.3_ph${P}_wide.npz ] && continue
  DM_PH=$P DM_KMAX=0.3 DM_CENTER=0.14302696,3.03664663,0.70 DM_TAG=_wide DM_DESIGN=$R/pkcomp_design_u_wide.npz python cosmo3_dm_fixed.py pkdesign 2>&1 | grep -E "pkdesign\] ->|Error|Trace"
done
