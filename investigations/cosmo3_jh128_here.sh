#!/bin/bash
# One joint-HMC process (cosmo3_muse.py jmap | jcal | jhmc | jstiff) of the 128^3 run (cosmo3_jh128_env.sh, SAMPLING_RESULTS 9.132) on one GPU:
#   cosmo3_jh128_here.sh MODE GPU TAG [VAR=val ...]     (extra VAR=val are exported; prints the PID; log $PSCRATCH/hyppm_runs/jh128_logs/<MODE>_<TAG>.log)
MODE=$1; G=$2; TAG=$3; shift 3
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh >/dev/null 2>&1
export MU_J_TAG=$TAG MU_J_B=1 MU_J_INT=split MU_J_CAL2=1 MU_J_RESUME=1
for kv in "$@"; do export "$kv"; done
CUDA_VISIBLE_DEVICES=$G nohup python cosmo3_muse.py $MODE >> /pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs/${MODE}_$TAG.log 2>&1 &
echo $!
