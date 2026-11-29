#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -J onion-multiscale
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/onion-multiscale-%j.out
# 2026-11-24 (user): the graded light cone at the visualizations/onion_zoom_b layout -- 256 per Gpc/h to 5 Gpc/h, 512 inside +-1.5 Gpc/h,
# 1024 inside +-500, 2048 inside +-125, and a 4096 tier inside +-50 h^-1 Mpc -- CENTRED ON THE MOST MASSIVE CLUSTER of the earlier full run
# (9.5e14 Msun/h within 2 h^-1 Mpc at (-43.2, -192.1, -5.6) h^-1 Mpc from its observer): the nest is translated by whole root cells
# ON_SHIFT_ROOT = (-11, -49, -1) x 3.906 = (-43.0, -191.4, -3.9) h^-1 Mpc (residual < 2 h^-1 Mpc), so the zooms are concentric on it.
# Dynamics: root and 512 tiers as before (8 steps from a = 0.1); 1024 / 2048 / 4096 tiers 32 steps from a = 0.05 (dx <= 1: sec 16).
# The root tier's 3-D light-cone field is SAVED (ON_SAVE_MAXN=2560, 67 GB): the light-cone cylinder figure (make_fig_lightcone_horn.py) needs it.
# One process per stage (earlier tiers strand GPU memory, DIFFPM_DESIGN sec 20): tiers 0+1, then 2, 3, 4 from the saved hand-over.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false LH_ALLOC=platform
export ON_LAYOUT=multiscale ON_NDEV=4 ON_REPS=1 ON_SHIFT_ROOT=-11,-49,-1 ON_SAVE_MAXN=2560
export ON_ENV0='{"HYPPM_IC_LEVELS": "2"}' ON_NP_FINE=32 ON_AINI_FINE=0.05
export ON_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale
mkdir -p $ON_OUT
nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
run() {  # start stop
  echo "=== stage: ON_START=$1 ON_STOP=$2 $(date)"
  ON_START=$1 ON_STOP=$2 ON_LOAD_STATE=$([ $1 -gt 0 ] && echo 1 || echo 0) python onion_forward.py > $ON_OUT/stage$1.log 2>&1
  rc=$?; grep -E '^\[onion|Error|RESOURCE|line [0-9]+, in' $ON_OUT/stage$1.log | grep -v cuInit | cut -c1-400
  [ $rc -eq 0 ] || { echo "stage $1 FAILED rc $rc"; exit $rc; }
}
run 0 0
run 1 1
run 2 2
run 3 3
run 4 4
# the cluster at the centre: the 4096 tier's density peak and the mass within 2 h^-1 Mpc (absolute check of the translation)
python - <<'EOF'
import numpy as np, json
from scipy import ndimage as ndi
O = "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale"
m = np.load(f"{O}/tier4_matter.npy", mmap_mode="r"); n = m.shape[0]; dx = 1000 / 4096
w = int(20 / dx); c = n // 2
sub = np.asarray(m[c - w:c + w, c - w:c + w, c - w:c + w], np.float64)
q = np.array(np.unravel_index(np.argmax(ndi.gaussian_filter(sub, 4)), sub.shape))
pos = (q - w + 0.5) * dx
g = (np.arange(2 * w) - q[:, None] + 0.5) * dx
G = np.sqrt(g[0][:, None, None] ** 2 + g[1][None, :, None] ** 2 + g[2][None, None, :] ** 2)
M2 = sub[G <= 2.0].sum() * dx ** 3 * 2.775e11 * 0.3175
r = dict(peak_offset_from_centre=pos.round(3).tolist(), M_within_2Mpc=M2, ref_M_within_2Mpc=9.45e14)
print("[cluster]", r); json.dump(r, open(f"{O}/cluster_check.json", "w"))
EOF
cp $ON_OUT/onion_record.json /global/u1/c/cjacobus/LocalPM/results/onion_forward_multiscale.json
echo "done $(date)"
