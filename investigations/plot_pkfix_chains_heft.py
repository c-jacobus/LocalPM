"""SAMPLING_RESULTS.md 9.16: traces of the fixed-phase P(k) HMC chains for Omega_m and their pooled samples against the exact grid
posterior. -> figures/omega_pkfix_chains.png"""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/omega_hmc_pkfix_per128heftx")
RES = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OM_TRUE = 0.3175

S = [onp.load(D / f"chain{c}" / f"pkchain_{c}.npz") for c in range(4)]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK})
fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
for c, z in enumerate(S):
    x = z["samples"]; na = int(z["n_adapt"])
    a0.plot(onp.arange(len(x)), x, color=COL[c], lw=1.4, label=f"chain {c}: {x[na:].mean():.4f} +- {x[na:].std():.4f}")
a0.axvspan(0, int(S[0]["n_adapt"]), color=GRID, zorder=0, label="step-size adaptation (discarded)")
a0.axhline(OM_TRUE, color=INK, ls="--", lw=1, label="truth 0.3175")
gm, gs = float(S[0]["grid_mean"]), float(S[0]["grid_sd"])
a0.axhspan(gm - gs, gm + gs, color="0.6", alpha=0.18, lw=0, label=f"exact grid posterior 68%: {gm:.4f} +- {gs:.4f}")
a0.set_xlabel("trajectory"); a0.set_ylabel(r"$\Omega_m$"); a0.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
pool = onp.concatenate([z["samples"][int(z["n_adapt"]):] for z in S])
fine, Uf = S[0]["fine"], S[0]["U_fine"]
pf = onp.exp(-(Uf - Uf.min())); pf /= onp.trapezoid(pf, fine)
a1.hist(pool, bins=24, density=True, histtype="stepfilled", color=COL[0], alpha=0.35, label=f"HMC pooled ({len(pool)}): {pool.mean():.4f} +- {pool.std():.4f}")
a1.plot(fine, pf, color=INK, lw=2, label="exact grid posterior")
a1.axvline(OM_TRUE, color=INK, ls="--", lw=1)
a1.set_xlabel(r"$\Omega_m$"); a1.set_ylabel("density"); a1.legend(frameon=False, fontsize=8)
for a in (a0, a1):
    a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
fig.suptitle("Omega_m from the galaxy power spectrum through the full HEFT + FoG forward, phases FIXED at the true ICs "
             "(128^3 periodic box; noise-only covariance at the fiducial cosmology)", fontsize=10.5, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "omega_pkfix_chains_heft.png", dpi=150)
print("->", FIG / "omega_pkfix_chains_heft.png")
