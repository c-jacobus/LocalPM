#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 06:00:00
#SBATCH -J onion-movie
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-movie-%j.out
# 2026-11-27 (user: "submit a job for a thin slice like this at high resolution to render such an animation with the forward evolution over
# cosmic time from a=0.01 to 1"): the multiscale nest of slurm/onion_multiscale.sbatch (same realisation, translated onto the cluster;
# 256 / 512 / 1024 / 2048 / 4096 per Gpc/h inside +-5000 / 1500 / 500 / 125 / 50 h^-1 Mpc), run as a SNAPSHOT at a = 1 (ON_SNAPSHOT: every
# particle at the same epoch, no light cone) with SN_MOVIE=1: each tile deposits the 7.8 h^-1 Mpc centre slab at 600 epochs geometric in a
# from 0.01 to 1 inside its step loop (hyppm/lightcone/movie_overrides.py; Hermite positions between steps, growth-scaled 2LPT before the
# N-body start). Root tier: every tile evolved (LH_ACTIVE_R 1e9: the 10 Gpc/h square's corners). Then the zoom + time movie is rendered.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=platform
export ON_LAYOUT=multiscale ON_NDEV=4 ON_REPS=1 ON_SHIFT_ROOT=-11,-49,-1 ON_SAVE=0 ON_RADIAL=0
export ON_ENV0='{"HYPPM_IC_LEVELS": "2", "LH_ACTIVE_R": "1e9"}' ON_NP_FINE=32 ON_AINI_FINE=0.05
export ON_SNAPSHOT=1.0 SN_MOVIE=1 SN_MOVIE_AMIN=0.01 SN_MOVIE_NF=600
export ON_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale_movie
mkdir -p $ON_OUT
nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
run() {  # stage
  echo "=== stage: $1 $(date)"
  ON_START=$1 ON_STOP=$1 ON_LOAD_STATE=$([ $1 -gt 0 ] && echo 1 || echo 0) python onion_forward.py > $ON_OUT/stage$1.log 2>&1
  rc=$?; grep -E '^\[onion|^\[movie|Error|RESOURCE|line [0-9]+, in' $ON_OUT/stage$1.log | grep -v cuInit | cut -c1-400
  [ $rc -eq 0 ] || { echo "stage $1 FAILED rc $rc"; exit $rc; }
}
for s in 0 1 2 3 4; do run $s; done
cp $ON_OUT/onion_record.json /global/u1/c/cjacobus/LocalPM/results/onion_forward_multiscale_movie.json
echo "=== render $(date)"
cd /global/u1/c/cjacobus/LocalPM/visualizations
MOV_TIME_DIR=$ON_OUT MOV_PROCS=32 python make_movie_onion_zoom.py 2>&1 | grep -v -e colorspacious -e "t = (C"
echo "done $(date)"
