#!/bin/bash
# Submit a CHAIN of 4-hour chunks of one sharded lightcone MAP run: each chunk starts after the previous one ends
# (afterany), resumes from the tag's state and exits at once if the run is already complete.
#   slurm/lc_chain.sh NODES(1|4) TAG N_CHUNKS [AFTER_JOBID] [extra sbatch --export vars, e.g. LH_NCH=6,LH_NZ=1]
set -euo pipefail
NODES=$1; TAG=$2; N=$3; PREV=${4:-}; EXTRA=${5:-}
S=/global/u1/c/cjacobus/LocalPM/slurm/lc_map_chunk_${NODES}node.sbatch
for i in $(seq 1 $N); do
  DEP=""; [ -n "$PREV" ] && DEP="--dependency=afterany:$PREV"
  PREV=$(sbatch --parsable $DEP --export=ALL,TAG=$TAG${EXTRA:+,$EXTRA} $S)
  echo "chunk $i of $TAG: job $PREV ${DEP}"
done
