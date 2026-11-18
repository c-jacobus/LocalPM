#!/bin/bash
# SAMPLING_RESULTS 9.108-9.112: run one joint-HMC process (cosmo3_muse.py jhmc / jmap / jcal / jstiff) on ONE GPU of an interactive node,
# k <= 0.3 self-mock, run dir $R/cosmo3_muse_jhmc_k03. Prints the PID. Extra VAR=val arguments are exported (they override the defaults).
#   slurm/cosmo3_jhmc_here.sh MODE GPU TAG [VAR=val ...]
# The verified chain configuration (9.110-9.112) is: MU_J_B=1 MU_J_CAL2=1 MU_J_INT=split OM_VIR_SMOOTH=1.5 MU_J_EPS=0.06 MU_J_L=24 MU_J_RESUME=1
MODE=$1; G=$2; TAG=$3; shift 3
cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_muse_env.sh
export OM_BM_SD=5,0.2,0.1,0.1,0.5 MU_RUN=jhmc_k03 OM_LIK_KMASK=0.3 MU_FREE=0,1,2,3 MU_PRE=masked MU_J_TAG=$TAG OM_END_TIME=$(( $(date +%s) + 5*3600 + 1800 )) \
       MU_P0=0.14302696453119998,3.0366466285505247,0.6736,1.2222309084468395,0.47837,-0.10194,-2.00395 \
       MU_J_S0=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_lik_k03_fd150/shat_mock1000.npy
for kv in "$@"; do export "$kv"; done
CUDA_VISIBLE_DEVICES=$G nohup python cosmo3_muse.py $MODE >> ../results/cosmo3-muse-$MODE-k03-$TAG.out 2>&1 &
echo $!
