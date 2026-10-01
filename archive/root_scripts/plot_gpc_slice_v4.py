"""Render the Gpc-volume v4 comparison: run_no_split_production (jit-wrapped, refit composite-
ratio corrected, CFL mult=1) vs DISCO-DJ reference (log-density), side by side, plus the residual
slice, plus r(k)/P_ratio(k) -- at this project's own standard 512^3, 1 Gpc/h production scale.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"

data = onp.load(RESULTS_DIR / "gpc_volume_v4_slice_data.npz")
summary = json.load(open(RESULTS_DIR / "gpc_volume_v4_summary.json"))

log_ours = data["log_ours"]
log_fft = data["log_fft"]
residual = data["residual"]
boxsize = float(data["boxsize"])
res_viz = int(data["res_viz"])
thickness = int(summary["slice_thickness_cells"])

extent = [0, boxsize, 0, boxsize]
vmin = onp.percentile(onp.concatenate([log_ours.ravel(), log_fft.ravel()]), 1)
vmax = onp.percentile(onp.concatenate([log_ours.ravel(), log_fft.ravel()]), 99.5)
res_lim = onp.percentile(onp.abs(residual), 99)

fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=True)

im0 = axes[0].imshow(log_ours.T, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
axes[0].set_title("hyppm run_no_split_production\n(jit + refit composite correction)\n$\\log_{10}(1+\\delta)$")
axes[0].set_xlabel("$x$ [$h^{-1}$ Mpc]")
axes[0].set_ylabel("$y$ [$h^{-1}$ Mpc]")
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

im1 = axes[1].imshow(log_fft.T, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
axes[1].set_title("DISCO-DJ reference (unsplit, spectral FFT)\n$\\log_{10}(1+\\delta)$")
axes[1].set_xlabel("$x$ [$h^{-1}$ Mpc]")
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

im2 = axes[2].imshow(residual.T, origin="lower", extent=extent, cmap="RdBu_r", vmin=-res_lim, vmax=res_lim)
axes[2].set_title("Residual\n$\\delta_{\\rm ours} - \\delta_{\\rm FFT}$")
axes[2].set_xlabel("$x$ [$h^{-1}$ Mpc]")
fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

fig.suptitle(
    f"Gpc-volume comparison (v4, production driver): N={summary['res']}$^3$ particles, "
    f"L={boxsize:.0f} $h^{{-1}}$Mpc, z_init={summary['z_init']:.0f} -> z=0, N_p={summary['n_p']}, "
    f"$c_s$={summary['cs']:.2f}, $\\tau$={summary['tau']:.4f}, res_pm={summary['res_pm']} | "
    f"slice: {thickness}-cell average at mesh index {summary['slice_mid_index']}/{res_viz}",
    fontsize=10,
)

outpath = RESULTS_DIR / "gpc_volume_v4_slice.png"
fig.savefig(outpath, dpi=150)
print(f"Saved {outpath}")

# Second figure: r(k) and P_ours/P_ref
k_r, r_k, n_modes_r = data["k_r"], data["r_k"], data["n_modes_r"]
k_t, t_k, n_modes_t = data["k_t"], data["t_k"], data["n_modes_t"]
valid_r = n_modes_r > 0
valid_t = n_modes_t > 0
k_nyq_half = float(summary["k_nyq_res_pm"]) / 2

fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
ax2[0].semilogx(k_r[valid_r], 1 - r_k[valid_r])
ax2[0].axhline(0.1, color="gray", ls="--", lw=1, label="0.1 target")
ax2[0].axvline(0.1, color="green", ls=":", lw=1, label="k=0.1 (science band)")
ax2[0].axvline(k_nyq_half, color="red", ls=":", lw=1, label="k_Nyq/2")
ax2[0].set_xlabel("k [h/Mpc]"); ax2[0].set_ylabel("1 - r(k)"); ax2[0].set_yscale("log")
ax2[0].set_title("Cross-correlation deficit"); ax2[0].legend(fontsize=8)

ax2[1].semilogx(k_t[valid_t], t_k[valid_t])
ax2[1].axhline(1.0, color="gray", ls="--", lw=1)
ax2[1].axhline(0.9, color="gray", ls=":", lw=1)
ax2[1].axhline(1.1, color="gray", ls=":", lw=1)
ax2[1].axvline(0.1, color="green", ls=":", lw=1, label="k=0.1 (science band)")
ax2[1].axvline(k_nyq_half, color="red", ls=":", lw=1, label="k_Nyq/2")
ax2[1].set_xlabel("k [h/Mpc]"); ax2[1].set_ylabel("P_ours / P_FFT")
ax2[1].set_title("Power ratio"); ax2[1].legend(fontsize=8)

outpath2 = RESULTS_DIR / "gpc_volume_v4_pk_diagnostics.png"
fig2.savefig(outpath2, dpi=150)
print(f"Saved {outpath2}")
