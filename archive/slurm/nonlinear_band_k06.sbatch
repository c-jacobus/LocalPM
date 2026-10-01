#!/bin/bash
#SBATCH --job-name=hyppm-nl-k06
#SBATCH -A nyx_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/nl-k06-%j.out
#
# The anneal-vs-control comparison redone with the band extended to k = 0.6, where NONLINEAR
# structure is actually present. Everything before this ran at k_max = k_Nyq/4 (0.20 at RES=256,
# 0.30 at RES=384), which is the validated 1%-phase band but is also deep in the quasi-linear
# regime -- the reconstructions there look Gaussian because at those scales they ARE.
#
# k = 0.6 at RES=512 is 0.373 k_Nyq, i.e. deliberately PAST this project's own R_nyq = 4
# convention. That is the point: the transfer is no longer 1 out there and the reconstruction has
# to fit modes the forward model reproduces imperfectly. `chunk_infer_anneal.py` measures T(k;s)
# at every rung, so the cost of leaving the validated band is reported rather than assumed.
#
# Memory: RES=512 needs ALL of `CA_F32=1` (float32 global elliptic fields -- the dynamics is
# float32 already), `CA_CHUNK=100000`, `BUF=24` (304^3 patches rather than 320^3) and the platform
# allocator. RES=512 with BUF=32 and float64 global fields does NOT fit on a 40 GB A100.
#
#   sbatch slurm/nonlinear_band_k06.sbatch

set -uo pipefail

export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
SC=/pscratch/sd/c/cjacobus/hyppm_results

cd /global/u1/c/cjacobus/LocalPM/investigations

COMMON="CA_RES=512 CA_BUF=24 CA_KMAX=0.6 CA_NMAX=8 CA_OPT=cg CA_F32=1 CA_CHUNK=100000"

echo "=== $(date) control: fixed N_P=8, band k<=0.6, 60 iterations ==="
env $COMMON HYPPM_OUT=$SC/nl512control60 CA_RUNGS=8 CA_ITERS=60 CA_TAG=nl512control60 \
  srun -n 1 -G 4 $PY chunk_infer_anneal.py
echo "=== $(date) control exit $? ==="

echo "=== $(date) anneal: N_P=1,2,4,8 with k_max slaved, same 60-iteration budget ==="
env $COMMON HYPPM_OUT=$SC/nl512anneal CA_RUNGS=1,2,4,8 CA_ITERS=10,10,10,30 CA_TAG=nl512anneal \
  srun -n 1 -G 4 $PY chunk_infer_anneal.py
echo "=== $(date) anneal exit $? ==="

for t in nl512control60 nl512anneal; do
  for f in dl model; do
    env HYPPM_OUT=$SC/$t srun -n 1 -G 1 $PY chunk_infer_anneal_render.py $t 4 $f
  done
done
echo "=== $(date) renders done ==="
