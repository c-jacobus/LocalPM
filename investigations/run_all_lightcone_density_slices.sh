#!/bin/bash
# Phase-sheet density slice for all 25 chunks, 4 at a time across the node's 4 GPUs. Requires
# lightcone_run_chunk_buffered.py to have already produced each chunk_{ix}_{iy}_lightcone_buffered
# .npz (with pos_full/crossed_full) -- see run_all_lightcone_chunks_buffered.sh.
set -e
cd "$(dirname "$0")"

source /global/common/software/nersc/pe/conda/26.1.0/Miniforge3-25.11.0-1/etc/profile.d/conda.sh
conda activate /pscratch/sd/c/cjacobus/conda-envs/LagrangianCA
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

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
  CUDA_VISIBLE_DEVICES=$gpu python3 lightcone_density_slice.py "$1" "$2" \
    > "/tmp/lightcone_density_${1}_${2}.log" 2>&1 &
  i=$((i + 1))
  if [ $((i % N_GPUS)) -eq 0 ]; then
    wait
    echo "=== batch of $N_GPUS done, $i/${#CHUNKS[@]} chunks launched ==="
  fi
done
wait
echo "=== ALL DENSITY SLICES DONE ==="
