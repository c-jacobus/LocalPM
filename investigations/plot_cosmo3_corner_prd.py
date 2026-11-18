"""SAMPLING_RESULTS 9.47 corner of (omega_m, ln 10^10 A_s, h) from HEFT P(k), phases marginalised, in the house PRD
style (`hyppm.plotting.corner`): the boxes' posteriors POOLED per group (a mixture showing where they sit, 68 / 95 %;
NOT a combined constraint), Abacus held-out boxes vs self-mocks, truth marked.
    python plot_cosmo3_corner_prd.py [free|held] [0.3|0.2]   ->  figures/cosmo3_pk_corner_{fr}_k{kc}_prd.{png,pdf}
Samples come from plot_cosmo3_corner.py's loader (same chains, same burn-in, same emulator for ln A_s)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")

from plot_cosmo3_corner import samples, TE, MK, TR, RG, NAMES, FIG
from hyppm.plotting.corner import corner

fr = sys.argv[1] if len(sys.argv) > 1 else "free"
kc = sys.argv[2] if len(sys.argv) > 2 else "0.3"
S = {"Abacus, 7 held-out boxes": np.concatenate([samples(b, fr, kc) for b in TE]),
     "self-mocks, 8 boxes": np.concatenate([samples(b, fr, kc) for b in MK])}
for k, v in S.items():
    print(f"{k}: {v.shape[0]} pooled samples; medians {np.median(v, 0).round(4)}")
lab = "coefficients free" if fr == "free" else "coefficients held"
fig, axes = corner(S, NAMES, ranges=RG, truth=TR, cell=2.0,
                   title=f"HEFT $P(k)$, phases marginalised\n{lab}, $k \\leq {kc}$\nposteriors pooled over boxes: 68 / 95 %")
print("ranges after reach-zero extension + tick snap:", [tuple(round(v, 4) for v in axes[2, j].get_xlim()) for j in range(2)] + [tuple(round(v, 4) for v in axes[2, 0].get_ylim())])
out = f"{FIG}/cosmo3_pk_corner_{fr}_k{kc}_prd"
fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
# the square-cell guarantee, checked rather than assumed
for ax in axes.flat:
    if ax is not None:
        b = ax.get_window_extent(fig.canvas.get_renderer())
        assert abs(b.width - b.height) < 0.5, (b.width, b.height)
print("written", out + ".{png,pdf}; every cell square to < 0.5 px")
