#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH -t 02:00:00
#SBATCH -J onion-mn
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-multinode-%j.out
# Multi-node graded onion, TIER-PARALLEL (DIFFPM_DESIGN.md 20.4, 2026-11-26): a tier needs only its parent's IC-stage hand-over (state_tier<i>.npz:
# coarse noise / 2LPT fields / noise crop / external fields), never the parent's N-body -- so (1) the IC chain runs once, tiers 0..3 in sequence
# (IC stages only, ON_START=4), then (2) the four tiers' N-body + crossing + painting run CONCURRENTLY, one node each. Wall time = IC chain + the
# slowest tier instead of the sum. Every tier field is saved as in a sequential run.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /global/u1/c/cjacobus/LocalPM/investigations
G=/pscratch/sd/c/cjacobus/hyppm_runs/onion/multinode; mkdir -p $G
export ON_ENV0='{"HYPPM_IC_LEVELS": "2"}'            # the root without the separate BAO level (sec 20); exported (it holds quotes)
COMMON="ON_LAYOUT=graded ON_C=320,320,320,384 ON_NDEV=4 ON_CHECK=0 ON_TIERS=4 ON_OUT=$G"
t0=$(date +%s)
if [ "${SKIP_IC:-0}" != 1 ]; then
  srun -N 1 -n 1 --gpus-per-task=4 env $COMMON LH_ALLOC=platform ON_START=4 ON_REPS=1 python onion_forward.py > $G/icchain.log 2>&1
fi
t1=$(date +%s); echo "IC chain (tiers 0..3 IC stages + hand-overs): $((t1 - t0)) s"
for T in 0 1 2 3; do
  SV=1; IW=30; [ $T = 0 ] && SV=0 && IW=45      # the root's whole-box field (62.5 GiB) is not saved (slabs only): with the host-side noise it
  # pushed the 256 GB node to 223 GiB and slowed the root 4x in the first run (job 62067486); the root takes the 45 GiB window cache (sec 20.4)
  srun -N 1 -n 1 --gpus-per-task=4 --exclusive bash -c "hostname; env $COMMON LH_ALLOC=bfc LH_FWD_ICW_CACHE_GIB=$IW ON_START=$T ON_LOAD_STATE=1 \
    ON_STOP_AFTER=$T ON_REPS=1 ON_SAVE=$SV python onion_forward.py" > $G/tier$T.log 2>&1 &
done
wait
t2=$(date +%s); echo "tiers in parallel: $((t2 - t1)) s; total $((t2 - t0)) s"
grep -hE 'pass 0:|tier . done|Traceback|RESOURCE' $G/tier*.log | cut -c1-220
