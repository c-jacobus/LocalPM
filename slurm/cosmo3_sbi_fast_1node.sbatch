#!/bin/bash
#SBATCH --job-name=hyppm-sbi-fast
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-sbi-fast-%j.out
# SAMPLING_RESULTS 9.120: the FAST score-compression bank (cosmo3_sbi_score.py): 12-step simulations at prior draws, compressed with the 2-step
# forward and a short MAP (default checkpoints 10 / 20 / 40); used with the P0 + P2 band powers of the same fields. Phase 1: this job's share of the
# simulations (skipped where they exist -- shared with the matched runs of cosmo3_sbi_score_1node.sbatch: same seeds, same fields). Phase 2:
# compression. RESUMABLE; job J of NJ takes the indices i = WPG 4 J + worker (mod WPG 4 NJ), so several can run at once.
#   sbatch --export=ALL,RES=256,SIMRUN=g256_k03,RUN=x256_np2,J=0,NJ=2 slurm/cosmo3_sbi_fast_1node.sbatch
# env: RES (cosmo3_sbi_env.sh), SIMRUN (run holding the simulations), RUN (compressions), N (1200), CHECK (10,20,40), NPC (2), WPG (workers per
#      GPU, default 1; 4 at 128^3), J / NJ.
set -uo pipefail
: "${RUN:?RUN}" "${SIMRUN:?SIMRUN}"; export RES=${RES:-256} N=${N:-1200} CHECK=${CHECK:-10,20,40} NPC=${NPC:-2} WPG=${WPG:-1} J=${J:-0} NJ=${NJ:-1}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): RES $RES sims $SIMRUN -> $RUN, compressor steps $NPC, N $N checkpoints $CHECK part $J/$NJ, $WPG workers per GPU"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 4*3600 ))
export END=$(( END_TS - 420 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  L=/global/u1/c/cjacobus/LocalPM/results; NW=$(( 4 * WPG * NJ ))
  pass() { for g in 0 1 2 3; do for j in $(seq 0 $(( WPG - 1 ))); do w=$(( 4 * WPG * J + WPG * g + j ))
             ( export NP=$1; source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_sbi_env.sh >/dev/null || exit 1
               CUDA_VISIBLE_DEVICES=$g OM_END_TIME=$END SB_RUN=$2 SB_SRC=$SIMRUN SB_N=$N SB_CHECK=$CHECK SB_WORKER=$w SB_NW=$NW python cosmo3_sbi_score.py $3 >> $L/cosmo3-sbi-$RUN-w$w.out 2>&1 ) &
           done; done; wait; }
  pass 12 $SIMRUN gen; pass $NPC $RUN comp
  for r in $SIMRUN $RUN; do echo $r; ls /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_$r/ | cut -c1-2 | sort | uniq -c; done'
echo "done $(date)"
