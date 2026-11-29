#!/bin/bash
#SBATCH --job-name=hyppm-hydromap
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/hydro-map-%j.out
# One 4-HOUR CHUNK of the hydro field-level MAP (investigations/hydro_map.py; FLUID_RESULTS sec 18): four independent runs, one per
# GPU -- the CONTROL (our forward at the true CAMELS CV_0 ICs + noise) and the three hydro codes' z = 0 gas fields (TNG, SIMBA,
# Astrid), cosmology and sub-grid parameters fixed at each code's 96-step fit. Each run resumes by itself from its tag's state and
# stops before the wall clock, so a run is a CHAIN of these jobs (afterany dependencies).
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export HM_N=${HM_N:-256} HM_STEPS=${HM_STEPS:-96} HM_ITERS=${HM_ITERS:-150} HM_STOPS=${HM_STOPS:-25} HM_KCAP=${HM_KCAP:-1.5}
SUFFIX=${SUFFIX:-v1}
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date) hydro MAP chunk ($SUFFIX: n $HM_N, steps $HM_STEPS, iters $HM_ITERS, k_cap $HM_KCAP) on $(hostname) ==="
i=0
for T in control_TNG TNG SIMBA Astrid; do
  CUDA_VISIBLE_DEVICES=$i python -u hydro_map.py $T hmap_${T}_${SUFFIX} > /global/u1/c/cjacobus/LocalPM/results/hydro-map-${T}-${SUFFIX}-${SLURM_JOB_ID}.log 2>&1 &
  i=$((i + 1))
done
wait
echo "=== $(date) chunk done ==="
