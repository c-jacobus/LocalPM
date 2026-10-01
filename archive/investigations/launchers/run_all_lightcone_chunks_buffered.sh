#!/bin/bash
# Buffered/open-boundary version of run_all_lightcone_chunks.sh -- see lightcone_run_chunk_buffered.py
# for why this fixes the visible chunk-boundary seams and the observer-corner tidal-field/structure
# issue the plain independent-periodic-chunk version had. Needs XLA_PYTHON_CLIENT_ALLOCATOR=platform
# (the reliable, if slower, fix this project has already established for allocator-fragmentation
# failures at this ~640^3-super-box memory scale -- a plain cuFFT batched-plan allocation failed
# without it, even though the raw byte totals fit comfortably in 40GB).
set -e
cd "$(dirname "$0")"

source /global/common/software/nersc/pe/conda/26.1.0/Miniforge3-25.11.0-1/etc/profile.d/conda.sh
conda activate /pscratch/sd/c/cjacobus/conda-envs/LagrangianCA
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform

CHUNKS=()
for ix in 0 1 2 3 4; do
  for iy in 0 1 2 3 4; do
    CHUNKS+=("$ix $iy")
  done
done

N_GPUS=4
i=0
for chunk in "${CHUNKS[@]}"; do
  gpu=$((i % N_GPUS))
  set -- $chunk
  CUDA_VISIBLE_DEVICES=$gpu python3 lightcone_run_chunk_buffered.py "$1" "$2" \
    > "/tmp/lightcone_chunk_${1}_${2}_buffered.log" 2>&1 &
  i=$((i + 1))
  if [ $((i % N_GPUS)) -eq 0 ]; then
    wait
    echo "=== batch of $N_GPUS done, $i/${#CHUNKS[@]} chunks launched ==="
  fi
done
wait
echo "=== ALL CHUNKS DONE ==="
