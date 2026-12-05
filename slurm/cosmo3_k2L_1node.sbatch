#!/bin/bash
#SBATCH --job-name=k2L
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2L-%j.out
# SAMPLING_RESULTS 9.180: LONG trajectories at level 2 (the constrained phases move ballistically: 1 - r per trajectory ~ L^2), four chains resumed from four
# independent equilibrated states (k2pn_b c0 / c2, k2pn_a c0 / c2: chains c0..c3; the start states are kept in cosmo3_muse_<XRUN>_start/). env XRUN, XL
# (trajectory length, jittered 0.5-1.5 x), EPSPIN (step, pinned at every resume). Resumable (chain afterany). Also runs in the debug QOS (-q debug -t 30).
set -uo pipefail
: "${XRUN:?XRUN}" "${XL:?XL}"; R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 120 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): $XRUN L $XL eps ${EPSPIN:-resumed}"; rm -f $R/cosmo3_muse_$XRUN/jhmc/chain_c*.lock; export PYR=2:65:1000000 DSEED=1000 XL
[ -n "${EPSPIN:-}" ] && export MU_J_EPS_PIN=$EPSPIN
for i in 0 1 2 3; do $L/tpyr.sh $XRUN $i $END >> $L/${XRUN}_c$i.log 2>&1 & done
wait; echo "done $(date)"
