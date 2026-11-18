#!/bin/bash
#SBATCH --job-name=hyppm-lc-hmcdesi2n
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-hmcdesi2n-%j.out
# One 4-HOUR CHUNK of the HMC over the DESI DR1-like 2 x 2 x 0.25 Gpc/h equatorial slab on TWO nodes (8 GPUs,
# 2 ranks, each owning an x-half of 512 rows) -- the layout the 2-node MAP (59148932) validated. Resumes from
# hmc/hmc_state.json + x_r{rank}.npy; a state left by the 1-NODE chunks (one x_r0.npy of all 1024 rows) is split
# into the two rank halves first. Stops before the wall clock.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export CH_KERNEL=gauss LH_DIST=1 LH_NCH=8 LH_NZ=1 LH_RECOMPUTE=1 LA_ITERS=100 LA_STRIDE=1
export LH_NBAR_MAP=/pscratch/sd/c/cjacobus/desi_dr1_nbar_slab2x2x025.npy
export LA_MODE=hmc LA_HMC_N=${LA_HMC_N:-300} LA_HMC_L=${LA_HMC_L:-20} LA_HMC_ADAPT=${LA_HMC_ADAPT:-40} LA_AUTORESUME=0
cd /global/u1/c/cjacobus/LocalPM/investigations
TAG=${TAG:-lchmc_desi_slab}
H=/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_map_sharded_$TAG/hmc
python - "$H" <<'EOF'
import os, sys, numpy as np
h = sys.argv[1]
x0 = np.load(f"{h}/x_r0.npy", mmap_mode="r")
if x0.shape[0] == 1024:                                   # a 1-rank state: split into the 2 rank x-slabs
    full = np.array(x0)
    for r in range(2):
        np.save(f"{h}/x_r{r}.tmp.npy", full[512 * r:512 * (r + 1)])
    np.save(f"{h}/x_full_1rank.npy", full)
    for r in range(2):
        os.replace(f"{h}/x_r{r}.tmp.npy", f"{h}/x_r{r}.npy")
    print("split the 1-rank HMC state into 2 rank slabs", flush=True)
else:
    print("HMC state already per-rank:", x0.shape, flush=True)
EOF
echo "=== $(date) HMC chunk of $TAG on 2 nodes ==="
srun -N 2 --ntasks-per-node=1 --gpus-per-node=4 python lightcone_map_sharded.py 128 auto:32 $TAG
echo "=== $(date) exit $? ==="
