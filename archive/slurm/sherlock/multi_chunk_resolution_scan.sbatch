#!/bin/bash
#SBATCH --job-name=hyppm-multichunk-res
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MEM:80GB
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/users/jacobus/hyppm_logs/multichunk_res-%j.out
#
# multi_chunk_resolution_scan.py at 512 (twenty-second session): the interactive OnDemand
# dashboard node this was first attempted on only grants ~8GB HOST ram (mem=7958M) regardless of
# its 32GB GPU -- a JupyterLab-session default, not sized for this workload. 512 was silently
# SIGKILL'd (exit 137, no Python traceback, no GPU RESOURCE_EXHAUSTED -- the classic signature of
# a host-side cgroup OOM, not a GPU memory limit). With host memory fixed (--mem=32G below), a
# SECOND, genuine GPU-memory wall appeared inside DISCO-DJ's OWN with_lpt (2nd-order LPT IC
# generation, nlpt_3d_jax.py) -- a 13.15GiB single allocation on a 32GB V100 -- unrelated to the
# chunking logic and unavoidable at RES_SUPER=512 on a 32GB card. GPU memory usage was modest at
# 128/256 (~8.5GB, well within 32GB), so this is specific to 512's IC generation. 128 and 256
# already completed successfully on the dashboard node and do not need rerunning here.

set -euo pipefail

ml --force purge >/dev/null 2>&1 || true
unset PYTHONPATH
ml devel python/3.12.1 cmake/3.31.4
ml math gsl/2.8 openblas/0.3.28
ml load gcc/14.2.0
source "$GROUP_HOME/hyppm/venv/bin/activate"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export HYPPM_OUT=$SCRATCH/hyppm_runs
mkdir -p "$HYPPM_OUT"

cd "$HOME/LocalPM/investigations"

echo "=== nvidia-smi at job start ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "=== host memory ==="
free -h

echo "=== 512 target run ==="
python3 -u multi_chunk_resolution_scan.py 512

echo "=== DONE ==="
