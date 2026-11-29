#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J onion-slice2048-dbg
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-slice2048-%j.out
# 2026-11-28 (user: "a 30 second animation of the central slice at 2048 resolution in the inner 200 Mpc/h from a=0.01 to now"; "submit a new
# version of the small zoom movie to run on its own, try the premium queue" -- no premium QOS on nyx_g: preempt, >= 2 h guaranteed): ONLY the 2048-per-Gpc/h tier (tier 3) of the multiscale nest,
# as a SNAPSHOT at a = 1 with SN_MOVIE=1 at 1800 epochs geometric in a from 0.01 (one per movie frame: 30 s at 60 fps). Its long band and
# noise come from the multiscale run's own hand-over state_tier2.npz (same seed / shift / IC settings; written after tier 2's IC stage,
# independent of the epoch), linked in read-only. Then the fixed-view movie of |x|, |y| < 100 h^-1 Mpc is rendered on the same node.
# DEBUG-QOS variant (2026-11-28, user: "try debug queue"): the simulation only (30 min); the movie is rendered by
# slurm/onion_slice_evolution_render.sbatch submitted with --dependency=afterok on this job.
# 2026-11-29: SN_MOVIE_RXY=100 -- only tiles meeting the 200 h^-1 Mpc view make frames (the first debug run timed out in the tile pass).
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=platform
export ON_LAYOUT=multiscale ON_NDEV=4 ON_REPS=1 ON_SHIFT_ROOT=-11,-49,-1 ON_SAVE=0 ON_RADIAL=0
export ON_ENV0='{"HYPPM_IC_LEVELS": "2"}' ON_NP_FINE=32 ON_AINI_FINE=0.05
export ON_SNAPSHOT=1.0 SN_MOVIE=1 SN_MOVIE_AMIN=0.01 SN_MOVIE_NF=1800 SN_MOVIE_RXY=100
SRC=/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale
export ON_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/onion/slice2048_movie
mkdir -p $ON_OUT
ln -sf $SRC/state_tier2.npz $ON_OUT/state_tier2.npz
[ -f $ON_OUT/onion_record.json ] || cp $SRC/onion_record.json $ON_OUT/onion_record.json
nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
echo "=== tier 3 $(date)"
ON_START=3 ON_STOP=3 ON_LOAD_STATE=1 python onion_forward.py > $ON_OUT/stage3.log 2>&1
rc=$?; grep -E '^\[onion|^\[movie|Error|RESOURCE|line [0-9]+, in' $ON_OUT/stage3.log | grep -v cuInit | cut -c1-400
[ $rc -eq 0 ] || { echo "tier 3 FAILED rc $rc"; exit $rc; }
cp $ON_OUT/onion_record.json /global/u1/c/cjacobus/LocalPM/results/onion_forward_slice2048_movie.json
echo "done $(date)"
