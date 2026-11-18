#!/bin/bash
#SBATCH --job-name=hyppm-sbi
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-sbi-%j.out
# SAMPLING_RESULTS 9.115-9.116: score compression + simulation-based inference with unknown phases (cosmo3_sbi_score.py) on one node, one worker per
# GPU (a 256^3 compression does not share a device). Each worker simulates prior draw i (if SB_SRC is this run), compresses it (L-BFGS MAP of the
# phases at the fiducial, scores at the SB_CHECK iterations, MAP saved), until 30 min before the job's end; then the band-resolved summaries at the
# saved MAPs. RESUMABLE and safe to run several at once: job J of NJ takes the indices i = 4 J + gpu (mod 4 NJ), files are written atomically.
#   sbatch --export=ALL,RES=256,RUN=g256_k03,J=0,NJ=6 slurm/cosmo3_sbi_score_1node.sbatch                    # simulate + matched compression
#   sbatch --export=ALL,RES=256,RUN=c256_np2,SRC=g256_k03,NPC=2,J=0,NJ=2 slurm/cosmo3_sbi_score_1node.sbatch # cheap (2-step) compressor, same sims
# env: RES (cosmo3_sbi_env.sh: 256 = 1000 Mpc/h), RUN, SRC (run holding the simulations; default RUN), NPC (BullFrog steps of the compressor;
#      default 12; simulations are only generated when NPC is unset), N (default 1200), CHECK (default 40,80,120), J / NJ.
set -uo pipefail
: "${RUN:?RUN}"; export RES=${RES:-256} SRC=${SRC:-$RUN} N=${N:-1200} CHECK=${CHECK:-40,80,120} J=${J:-0} NJ=${NJ:-1}
MODE=both; [ -n "${NPC:-}" ] && MODE=comp; export MODE NP=${NPC:-12}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): RES $RES run $RUN src $SRC mode $MODE steps $NP N $N checkpoints $CHECK part $J/$NJ"
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 6*3600 ))
export BAND=${BAND:-1}   # BAND=0: no band-resolved pass (9.117: no gain at the converged MAP), compress until 7 min before the end
export END1=$(( END_TS - 1800 )) END2=$(( END_TS - 240 )); [ "$BAND" = 0 ] && export END1=$(( END_TS - 420 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_sbi_env.sh || exit 1
  export SB_RUN=$RUN SB_SRC=$SRC SB_N=$N SB_CHECK=$CHECK SB_SAVE_S=1 SB_NW=$(( 4 * NJ )); L=/global/u1/c/cjacobus/LocalPM/results
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g SB_WORKER=$(( 4 * J + g )) OM_END_TIME=$END1 python cosmo3_sbi_score.py $MODE >> $L/cosmo3-sbi-$RUN-w$(( 4 * J + g )).out 2>&1 & done; wait
  [ "$BAND" = 0 ] ||
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g SB_WORKER=$(( 4 * J + g )) OM_END_TIME=$END2 python cosmo3_sbi_score.py band >> $L/cosmo3-sbi-$RUN-w$(( 4 * J + g )).out 2>&1 & done; wait
  ls /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_$RUN/ | cut -c1-2 | sort | uniq -c'
echo "done $(date)"
