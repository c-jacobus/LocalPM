"""Figures for abacus_deposition_compare.py (SAMPLING_RESULTS 9.130):  python plot_abacus_deposition_compare.py TEST TARGET
-> figures/abacus_deposition_fields_<TEST>_<TARGET>.png (real space x-y, redshift space x-z with the LOS vertical; 1 + delta smoothed with a
   3 Mpc/h Gaussian, projected over 31 Mpc/h), figures/abacus_deposition_tr_<TEST>_<TARGET>.png (T = sqrt(P_model / P_target) and r in 3 mu bins)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style, SERIES, MUTED   # noqa: E402
from hyppm.balance_cmaps import balance_blue                     # noqa: E402
from matplotlib.colors import ListedColormap                     # noqa: E402
TEST, TARGET = sys.argv[1], sys.argv[2]; use_prd_style(); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_evolved_ops")
z = np.load(R / f"deposition_compare_{TEST}_{TARGET}.npz"); J = json.loads((ROOT / "results" / f"abacus_deposition_compare_{TEST}_{TARGET}.json").read_text()); n, BOX = 256, 500.0; dx = BOX / n
k1 = 2 * np.pi * np.fft.fftfreq(n, dx); k3 = 2 * np.pi * np.fft.rfftfreq(n, dx); G = np.exp(-0.5 * (k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2) * 3.0 ** 2)
sm = lambda f: np.fft.irfftn(np.fft.rfftn(f) * G, s=(n,) * 3); cm = balance_blue().to_mpl(); h = 128; w = 16
rows = [("real", "real space ($x$-$y$)", lambda f: 1 + sm(f)[:h, :h, 100:100 + w].mean(2), ["Abacus galaxies", "ours: HEFT deposit", "theirs: Eulerian (fitted)", "Eulerian b1, b2"]),
        ("rsd", "redshift space ($x$-$z$, LOS vertical)", lambda f: 1 + sm(f)[:h, 100:100 + w, :h].mean(1), ["Abacus galaxies", "ours: HEFT + potential width", "theirs: Eulerian (fitted)", "Eulerian b1, b2 + potential width"])]
fig, ax = plt.subplots(2, 4, figsize=(17, 8.6), constrained_layout=True)
for i, (sp, rl, cut, labs) in enumerate(rows):
    ims = [cut(z[f"{sp}|{l}"].astype(float)) for l in labs]; vmax = np.percentile(ims[0], 99.7)
    for j, (im, l) in enumerate(zip(ims, labs)):
        a = ax[i, j]; pc = a.imshow(im.T, origin="lower", extent=(0, h * dx, 0, h * dx), cmap=cm, vmin=0, vmax=vmax, interpolation="nearest"); a.set_title(l, fontsize=11)
        a.tick_params(labelsize=9); a.set_xlabel(r"$x$ [Mpc/$h$]", fontsize=10); a.set_ylabel((r"$y$" if sp == "real" else r"$z_{\rm LOS}$") + r" [Mpc/$h$]" if j == 0 else "", fontsize=10); a.text(0.03, 0.95, rl if j == 0 else f"min {im.min():.2f}", transform=a.transAxes, color="w", fontsize=9, va="top")
    cb = fig.colorbar(pc, ax=ax[i, :], shrink=0.85, pad=0.015); cb.set_label(r"$1+\delta$", fontsize=11); cb.ax.tick_params(labelsize=9)
fig.suptitle(f"Galaxy deposition on a matched forward vs AbacusSummit HOD galaxies ({TARGET}, ph{TEST}; fitted on ph{J['train']})", fontsize=11)
fig.savefig(ROOT / "figures" / f"abacus_deposition_fields_{TEST}_{TARGET}.png", dpi=150, bbox_inches="tight")

k = np.array(J["k"]); mu = J["mu_edges"]; col = {"ours: HEFT deposit": SERIES[0], "ours: HEFT + potential width": SERIES[2], "theirs: Eulerian (fitted)": SERIES[1], "theirs: Eulerian (their fiducial)": SERIES[3], "Eulerian b1, b2": SERIES[4], "Eulerian b1, b2 + potential width": SERIES[5]}
fig, ax = plt.subplots(4, 3, figsize=(12, 11), sharex=True)
for ri, (sp, q, yl) in enumerate([("real", "T", "T, real space"), ("real", "r", "r, real space"), ("rsd", "T", "T, redshift space"), ("rsd", "r", "r, redshift space")]):
    for j in range(3):
        a = ax[ri, j]
        for lab, d in J["tr"][sp].items():
            a.plot(k, np.array(d[q])[j], color=col[lab], lw=1.6, label=lab)
        if q == "r":
            pt = np.array(next(iter(J["tr"][sp].values()))["Pt"])[j]; a.plot(k, np.sqrt(np.clip(1 - J["shot"] / pt, 0, 1)), color=MUTED, ls=":", lw=1.2, label="Poisson expectation, sqrt(1 - 1/(n P))")
            a.set_ylim(0.3, 1.0)
        else:
            a.axhline(1, color=MUTED, lw=0.8); a.set_ylim(0.2, 1.4)
        a.set_xscale("log"); a.set_xlim(0.03, 1.0)
        if ri == 0:
            a.set_title(rf"${mu[j]:.2f}\leq\mu<{min(mu[j + 1], 1):.2f}$")
        if j == 0:
            a.set_ylabel(yl)
        if ri == 3:
            a.set_xlabel(r"$k$ [$h$/Mpc]")
h1, l1 = ax[3, 0].get_legend_handles_labels(); fig.legend(h1, l1, frameon=False, loc="lower center", ncol=4, fontsize=9)
fig.suptitle(f"$T=\\sqrt{{P_{{\\rm model}}/P_{{\\rm Abacus}}}}$ and $r(k,\\mu)$ against AbacusSummit HOD galaxies ({TARGET}), test box ph{TEST}", fontsize=12); fig.tight_layout(rect=(0, 0.05, 1, 0.98))
fig.savefig(ROOT / "figures" / f"abacus_deposition_tr_{TEST}_{TARGET}.png", dpi=150); print("ok")
