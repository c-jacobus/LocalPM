#!/bin/bash
#SBATCH --job-name=hyppm-muse-ens
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-muse-ens-%j.out
# SAMPLING_RESULTS 9.98: MUSE on an ENSEMBLE of data sets against one shared simulation set (cosmo3_muse.py rune), one worker per GPU,
# RESUMABLE: the run directory ($R/cosmo3_muse_$MU_RUN) keeps every round's results, warm-start MAPs and the finite-difference H; stale
# claim locks left by a killed job (lock without result) are removed here before the workers start. Chain short jobs with
#   sbatch --dependency=afterany:<prev> --export=ALL,MU_RUN=...,MU_DATA_LIST=...,... slurm/cosmo3_muse_ensemble_1node.sbatch
# Required: MU_RUN, MU_DATA_LIST. Optional (defaults): MU_FREE 0,1,2,3 (theta + b1), MU_NSIM 31, MU_ROUNDS 12, MU_HFD_ROUNDS 0,
# MU_CENTER ensemble, MU_TRUST 2, MU_OM0 0.27, MU_P0, MU_WARM_FROM (a run directory to copy shat_sim*.npy from, first job only), OM_LIK_KMASK 0.2.
set -uo pipefail
: "${MU_RUN:?set MU_RUN}" "${MU_DATA_LIST:?set MU_DATA_LIST}"
R=/pscratch/sd/c/cjacobus/hyppm_runs; D=$R/cosmo3_muse_$MU_RUN; mkdir -p $D
echo "job $SLURM_JOB_ID run $MU_RUN data $MU_DATA_LIST node $SLURM_JOB_NODELIST $(date)"
for f in $(find $D -maxdepth 1 -name "r*_*.lock" -mmin +90); do [ -f "${f%.lock}.npz" ] || { rm -f "$f"; echo "removed stale lock $(basename $f)"; }; done   # only locks older than 90 min: another node may be sharing the run
if [ -n "${MU_WARM_FROM:-}" ] && ! ls $D/shat_sim000.npy >/dev/null 2>&1; then cp $MU_WARM_FROM/shat_sim*.npy $D/ && echo "warm starts copied from $MU_WARM_FROM"; fi
END=$(( $(date +%s) + 2*3600 - 600 ))
export MU_RUN MU_DATA_LIST OM_END_TIME=$END MU_FREE=${MU_FREE:-0,1,2,3} MU_NSIM=${MU_NSIM:-31} MU_ROUNDS=${MU_ROUNDS:-12} MU_HFD_ROUNDS=${MU_HFD_ROUNDS-0} \
       MU_CENTER=${MU_CENTER:-ensemble} MU_TRUST=${MU_TRUST:-2} MU_OM0=${MU_OM0:-0.27} OM_LIK_KMASK=${OM_LIK_KMASK:-0.2} MU_NITER=${MU_NITER:-100} MU_WARM_ITS=${MU_WARM_ITS:-30} MU_HFD_M=${MU_HFD_M:-12}
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  cd /global/u1/c/cjacobus/LocalPM/investigations; source cosmo3_muse_env.sh; [ -n "${MU_BM_SD:-}" ] && export OM_BM_SD=$MU_BM_SD; echo "OM_BM_SD=$OM_BM_SD"
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g MU_WORKER=$g python cosmo3_muse.py rune >> ../results/cosmo3-muse-ens-$MU_RUN-w$g.out 2>&1 & sleep 5; done; wait'
echo "done $(date); rounds: $(ls $D/round*.json 2>/dev/null | wc -l)"
