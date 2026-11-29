#!/bin/bash
#SBATCH --job-name=hyppm-1pmap
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 08:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/camels-1pmap-%j.out
# FLUID_RESULTS sec 21: MAP + Fisher of our sub-grid theta (summary likelihood, 256^3 x 96, seed-67 phases) for each CAMELS 1P run of one
# code, so theta can be regressed on the code's own (A_SN1, A_AGN1, A_SN2, A_AGN2). CODE = TNG | SIMBA | Astrid; RUNS = space-separated list
# (default: the 16 astrophysical 1P runs); 4 GPUs work through the list (round robin). A run waits for its truth file (the download +
# conversion loop fills them in); a recorded run is skipped.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
CODE=${CODE:-TNG}
RUNS=${RUNS:-"p3_n2 p3_2 p4_n2 p4_2 p5_n2 p5_2 p6_n2 p6_2 p3_n1 p3_1 p4_n1 p4_1 p5_n1 p5_1 p6_n1 p6_1"}
R=/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng
cd /global/u1/c/cjacobus/LocalPM/investigations
lc=$(echo $CODE | tr A-Z a-z)
echo "=== $(date) 1P MAPs for $CODE: $RUNS ==="
worker() {   # gpu, runs...
  local g=$1; shift
  for r in "$@"; do
    tag=map256_${CODE}_1P_${r}_summary
    if python -c "import json,sys; sys.exit(0 if '$tag' in json.load(open('../results/gate_hydro_theta_hmc.json')) else 1)" 2>/dev/null; then
      echo "skip $tag (recorded)"; continue; fi
    for i in $(seq 1 240); do [ -f $R/truth_${lc}_1p_${r}.npz ] && break; sleep 60; done
    [ -f $R/truth_${lc}_1p_${r}.npz ] || { echo "no truth for $r"; continue; }
    CUDA_VISIBLE_DEVICES=$g SM_IC=dL_unit_256_1P.npy HT_START_FIT=${CODE}_s96 HT_NSAMP=0 HT_NEWTON=6 \
      python -u hydro_theta_hmc.py ${CODE}_1P_${r} summary $tag > ../results/camels-1pmap-${CODE}-${r}-${SLURM_JOB_ID}.log 2>&1
    echo "$(date) done $tag"
  done
}
arr=($RUNS)
for g in 0 1 2 3; do
  mine=(); for ((i=g; i<${#arr[@]}; i+=4)); do mine+=(${arr[$i]}); done
  worker $g "${mine[@]}" &
done
wait
echo "=== $(date) done ==="
