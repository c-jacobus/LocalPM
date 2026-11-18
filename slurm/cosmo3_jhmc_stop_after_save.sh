#!/bin/bash
# SAMPLING_RESULTS 9.113: stop the given joint-HMC chains on THIS node right after their next 10-trajectory save (chain_<tag>.json length
# reaches the next multiple of 10), so no computed trajectory is lost.   slurm/cosmo3_jhmc_stop_after_save.sh TAG [TAG ...]
D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jhmc_k03/jhmc; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
len() { $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['rec']))" "$D/chain_$1.json" 2>/dev/null || echo 0; }
declare -A target
for t in "$@"; do n=$(len $t); target[$t]=$(( (n / 10 + 1) * 10 )); done
left="$*"
while [ -n "$left" ]; do
  nl=""
  for t in $left; do
    if [ "$(len $t)" -ge "${target[$t]}" ]; then
      for p in $(ps -eo pid,args | grep "[c]osmo3_muse.py jhmc" | awk '{print $1}'); do
        tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "MU_J_TAG=$t" && kill $p && echo "stopped $t (pid $p) after save at ${target[$t]} $(date)"
      done
    else nl="$nl $t"; fi
  done
  left=$(echo $nl); if [ -n "$left" ]; then sleep 15; fi
done
