"""Side-by-side HMF residual plot, per direct request: (model/truth - 1) vs log10(M) for the
plain CIC baseline (left) and A3 (f=0.25, eps_soft=0.3, this project's own current best model,
right), sharing a y-axis so the two residual SHAPES are directly comparable. Reuses already-cached
HMF arrays (`hmf_compare.py`'s own `hmf_results.npz` for Quijote truth + baseline;
`hmf_mass_stratified_f025.py`'s own `hmf_mass_stratified_f025_results.npz` for A3 f=0.25) -- no new
FoF/HMF build needed."""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import apply_style, savefig_both

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOG_M_FLOOR = onp.log10(15 * 6.6e11)  # matches hmf_compare.py's own N_MIN_FLOOR=15, M_P=6.6e11


def main():
    d_main = onp.load(CACHE_DIR / "hmf_results.npz")
    mass_ctrs = d_main["quijote_true_mass_ctrs"]
    hmf_true = d_main["quijote_true_hmf"]
    hmf_baseline = d_main["baseline_hmf"]

    d_a3 = onp.load(CACHE_DIR / "hmf_mass_stratified_f025_results.npz")
    assert onp.allclose(d_a3["mass_ctrs"], mass_ctrs, equal_nan=True), \
        "mass grids must match to compare residuals directly"
    hmf_a3 = d_a3["hmf_a3"]

    with onp.errstate(divide="ignore", invalid="ignore"):
        resid_baseline = hmf_baseline / hmf_true - 1.0
        resid_a3 = hmf_a3 / hmf_true - 1.0

    valid = onp.isfinite(resid_baseline) & (mass_ctrs >= LOG_M_FLOOR)

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)

    for ax, resid, label, color in [
        (axes[0], resid_baseline, "Baseline (CIC)", "C0"),
        (axes[1], resid_a3, r"Ours (A3, $f{=}0.25$)", "C3"),
    ]:
        ax.axhline(0.0, color="k", lw=1.0, alpha=0.6)
        ax.plot(mass_ctrs[valid], resid[valid], color=color, lw=1.8)
        ax.fill_between(mass_ctrs[valid], resid[valid], 0.0, color=color, alpha=0.15)
        ax.set_xlabel(r"$\log_{10}(M\,[h^{-1}M_\odot])$")
        ax.set_title(label, fontsize=12)
        ax.set_xlim(LOG_M_FLOOR, 15.0)
        ax.set_ylim(-0.25, 0.15)

    axes[0].set_ylabel(r"$\mathrm{d}n/\mathrm{d}\log_{10}M$ residual (model/truth $-$ 1)")
    fig.suptitle(r"Quijote fiducial, $z=0$, $1\,h^{-1}\mathrm{Gpc}$, $M_{\rm min}=1{\times}10^{13}$",
                fontsize=10, y=1.01)
    fig.tight_layout()

    out_path = RESULTS_DIR / "hmf_residual_side_by_side"
    savefig_both(fig, str(out_path))
    print(f"Saved {out_path}.{{pdf,png}}")

    # print the numbers behind the plot, for the record
    print(f"\n{'log10(M)':>10} {'baseline resid':>16} {'A3 resid':>12}")
    for i in range(0, len(mass_ctrs), 10):
        if not valid[i]:
            continue
        print(f"{mass_ctrs[i]:>10.3f} {resid_baseline[i]:>16.4f} {resid_a3[i]:>12.4f}")
    print("DONE")


if __name__ == "__main__":
    main()
