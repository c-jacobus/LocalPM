"""Diagnose a direct user report: the 'True Abacus matter field (z=0.2)' panel in
abacus_latetime_convergence.png looks like noise, not cosmic web, at RES=64. Checks (in order):
(1) shot noise level vs signal power (already known P_shot from the cached reduction);
(2) whether coherent structure IS present at finer resolution (128/256) via the same validated
fourier_downsample, i.e. is RES=64 simply too coarse to visually resolve filaments;
(3) whether mild Gaussian smoothing of the RES=64 field itself reveals the same large-scale
structure our own forward-evolved model shows.
"""
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from abacus_chunked_highres_compare import fourier_downsample

CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres"
BOXSIZE = 2000.0

d512 = onp.load(f"{CACHE_DIR}/abacus_z0.2_res512.npz")
delta_deconv = d512["delta_deconv"].astype(onp.float64)
P_shot = float(d512["P_shot"])
print(f"P_shot={P_shot:.4f} (Mpc/h)^3, native RES=512 std={delta_deconv.std():.3f}")

prod = onp.load(f"{CACHE_DIR}/bias_layer_products.npz")
dm64 = prod["delta_matter_true"].astype(onp.float64)
print(f"RES=64 (cached, used in figures) std={dm64.std():.4f}")

# Fresh downsample at several resolutions from the SAME native field, using the already-validated
# fourier_downsample (exact truncation + (n2/n1)^3 renorm).
res_list = [64, 128, 256]
fields = {r: fourier_downsample(delta_deconv, r) for r in res_list}
for r in res_list:
    print(f"RES={r}: std={fields[r].std():.4f} (fresh downsample, cf cached RES=64 std="
         f"{dm64.std():.4f} for r=64)")

# Physical z-location matching what the production figures slice at (index res//2 -> same
# physical z for every resolution since it's always the box mid-plane).
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, r in enumerate(res_list):
    f = fields[r]
    sl = r // 2
    vmax = onp.percentile(onp.abs(f), 99)
    axes[0, i].imshow(f[sl], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    axes[0, i].set_title(f"RES={r} (fresh downsample, native slice)")
    axes[0, i].set_xticks([]); axes[0, i].set_yticks([])

# Bottom row: RES=64 field at increasing Gaussian-smoothing sigma (in CELLS), testing the user's
# own "perhaps it needs to be smoothed?" hypothesis directly.
f64 = fields[64]
sl64 = 32
for i, sigma in enumerate([0, 1, 2]):
    fs = gaussian_filter(f64, sigma=sigma, mode="wrap") if sigma > 0 else f64
    vmax = onp.percentile(onp.abs(f64), 99)
    axes[1, i].imshow(fs[sl64], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    axes[1, i].set_title(f"RES=64, Gaussian sigma={sigma} cells ({sigma * BOXSIZE / 64:.1f} Mpc/h)")
    axes[1, i].set_xticks([]); axes[1, i].set_yticks([])

fig.suptitle("Diagnosing 'true Abacus field looks like noise': resolution + smoothing sweep "
            "(same native reduction, same z-slice)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = "/global/u1/c/cjacobus/LocalPM/results/p_suite/diagnose_abacus_matter_noise.png"
fig.savefig(out, dpi=130)
print("saved", out)
