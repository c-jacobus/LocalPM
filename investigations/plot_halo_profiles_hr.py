"""Figure of halo_profiles_hr.py (2026-11-22): stacked rho_model / rho_truth vs r / R_t and sigma_v ratio vs mass, per arm.
    python plot_halo_profiles_hr.py   -> figures/halo_profiles_hr.{pdf,png}"""
import json
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyppm.plotting.style import use_prd_style
use_prd_style()
R = Path(__file__).resolve().parents[1]
A = json.load(open(R / "results/halo_profiles_hr.json"))
B = json.load(open(R / "results/halo_profiles_hr_steps_eps.json"))
arms = [("1x32", A, r"$1\times$ mesh, 32 steps"), ("2x32", A, r"$2\times$ mesh, 32 steps"), ("pp32", A, r"P3M, 32 steps"),
        ("pp64", B, r"P3M, 64 steps"), ("pp32e10", B, r"P3M, 32 steps, $\epsilon=0.1\,\Delta x$")]
cols = ["#9a9a9a", "#4c72b0", "#c44e52", "#8c1c13", "#dd8452"]
rc = onp.asarray(A["r_centres_over_Rt"])
bins = list(A["arms"]["pp32"]["bins"].keys())
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
for j, b in enumerate([bins[0], bins[-1]]):
    for (k, D, lab), c in zip(arms, cols):
        ax[j].plot(rc, D["arms"][k]["bins"][b]["rho_ratio_mean_per_shell"], color=c, lw=1.3, label=lab)
    ax[j].axhline(1, color="k", lw=0.6); ax[j].set_xscale("log"); ax[j].set_ylim(0, 1.6)
    lo, hi = b.split("-")
    ax[j].set_title(r"$%s \leq M < %s\,h^{-1}M_\odot$" % (lo.replace("e+", r"\times10^{") + "}", hi.replace("e+", r"\times10^{") + "}"), fontsize=9)
    ax[j].set_xlabel(r"$r / R_{200m}$"); ax[j].set_ylabel(r"$\rho_{\rm model} / \rho_{\rm Quijote}$ (stacked)")
ax[0].legend(fontsize=7, frameon=False)
mc = [onp.sqrt(float(b.split("-")[0]) * min(float(b.split("-")[1]), 3e15)) for b in bins]
for (k, D, lab), c in zip(arms, cols):
    s = [D["arms"][k]["bins"][b]["sigma_ratio_median"] for b in bins]
    e = onp.asarray([D["arms"][k]["bins"][b]["sigma_ratio_p16_p84"] for b in bins]).T
    ax[2].errorbar(mc, s, yerr=[onp.asarray(s) - e[0], e[1] - onp.asarray(s)], color=c, marker="o", ms=3, lw=1, capsize=2)
ax[2].axhline(1, color="k", lw=0.6); ax[2].set_xscale("log"); ax[2].set_ylim(0.4, 1.05)
ax[2].set_xlabel(r"$M_{\rm FoF}\ [h^{-1}M_\odot]$"); ax[2].set_ylabel(r"$\sigma_v^{\rm model} / \sigma_v^{\rm Quijote}$ (inside $R_{200m}$)")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(R / f"figures/halo_profiles_hr.{ext}", dpi=170)
print("ok")
