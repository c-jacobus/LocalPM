"""2D density-slice comparison across all 3 single-GPU-feasible resolutions, at the box's own
physical mid-plane (boxsize/2, the SAME physical location for every config since BOXSIZE=1000
throughout), using IDENTICAL initial conditions up to each config's own Nyquist
(`run_gpc_volume_multiscale.py`'s own `enforce_mode_stability=True` IC generation) -- so any
visible difference between panels is real resolution-dependent structure, not a different random
realization. Each panel shown at its own native resolution/pixel count (256^2, 320^2, 384^2), not
resampled to a common grid, so finer resolutions genuinely show more resolved detail, not just a
smoother version of the same pixels.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"
P_SUITE_DIR = RESULTS_DIR / "p_suite"

CONFIGS = [
    ("mesh-only\nres=256/res_pm=512", P_SUITE_DIR / "multiscale_mesh512.npz"),
    ("matched\nres=res_pm=320", P_SUITE_DIR / "multiscale_matched320.npz"),
    ("matched\nres=res_pm=384", P_SUITE_DIR / "multiscale_matched384.npz"),
]

datas = [onp.load(path) for _, path in CONFIGS]
boxsize = float(datas[0]["boxsize"])

# Shared color scale across all 3 panels (percentile-based, pooled) so brightness is directly
# comparable, not independently stretched per panel.
all_log = onp.concatenate([d["log_ours"].ravel() for d in datas])
vmin = onp.percentile(all_log, 1)
vmax = onp.percentile(all_log, 99.5)

fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
extent = [0, boxsize, 0, boxsize]

for ax, (label, path), d in zip(axes, CONFIGS, datas):
    res_viz = int(d["res_viz"])
    t_warm = float(d["t_warm"])
    im = ax.imshow(d["log_ours"].T, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
    ax.set_title(f"{label}\n{res_viz}$^3$ mesh, {t_warm:.1f}s/Gpc", fontsize=10)
    ax.set_xlabel("$x$ [$h^{-1}$ Mpc]")
axes[0].set_ylabel("$y$ [$h^{-1}$ Mpc]")
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="$\\log_{10}(1+\\delta)$")

fig.suptitle("Same large-scale structure at 3 resolutions -- identical initial conditions up to "
            "each resolution's own Nyquist\n(box mid-plane, boxsize=1000 $h^{-1}$Mpc, "
            "run_no_split_production with the promoted field_subcycle speedup)", fontsize=11)

outpath = RESULTS_DIR / "multiscale_slices.png"
fig.savefig(outpath, dpi=150)
print(f"Saved {outpath}")
