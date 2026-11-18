#!/bin/bash
# Wait for an INTERACTIVE lightcone MAP driver (its pid) to exit, then submit one 4-hour continuation chunk of the
# BGS_ANY 2 x 2 x 1 MAP (slurm/lc_map_bgsany_2x2x1_1node.sbatch, which resumes from the tag's state). The jupyter
# allocation's SLURM_* variables are stripped first (feedback_sbatch_from_jupyter: they leak into the new job).
#   nohup slurm/lc_bgsany_continue_after.sh PID [N_CHUNKS] &
PID=$1; N=${2:-1}
while kill -0 $PID 2>/dev/null; do sleep 60; done
cd /global/u1/c/cjacobus/LocalPM
LOG=/pscratch/sd/c/cjacobus/hyppm_runs/lcmap_bgsany_2x2x1_submit.log
PREV=""
for i in $(seq 1 $N); do
  DEP=""; [ -n "$PREV" ] && DEP="--dependency=afterany:$PREV"
  PREV=$(env $(env | grep -oE '^SLURM_[A-Z_]+' | sed 's/^/-u /') sbatch --parsable $DEP slurm/lc_map_bgsany_2x2x1_1node.sbatch 2>>$LOG)
  echo "$(date) chunk $i submitted: job $PREV $DEP" >> $LOG
done
