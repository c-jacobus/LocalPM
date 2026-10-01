"""Session-2 request: regenerate the spectral-ratio (P_ratio/T(k)) comparison in KALEIDO's own
`Stat_Plots.ipynb` style (`plot_style.py`) -- semi-log x, reference lines at 0 and +/-0.01,
per-curve color from `cmocean.cm.phase`, PRD-style serif/inward-tick axes. This becomes the new
default style for spectral-ratio plots in this project going forward.
"""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import apply_style, color_sequence, savefig_both

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("baseline_check", "Baseline (CIC)"),
    ("a1_hc3_S6", "A1 (S=6, output-only)"),
    ("a2_result", "A2 (Gaussian, in-loop)"),
    ("a2_bspline_result", "A2 (B-spline fix, in-loop)"),
    ("a2_cic_control_result", "A2 CIC-control"),
    ("a3_result", "A3 (gated stencil, f=0.1)"),
    ("a3_f0.25", "A3 (f=0.25, near-saturated)"),
    ("a4_alpha0_control", "A4 (adhesion, same-res control)"),
    ("a6_result_v2", "A6 (two-tier, corrected)"),
]


def load(tag):
    p = CACHE_DIR / f"{tag}_pk_result.npz"
    if p.exists():
        d = onp.load(p)
        return d["k"], d["T"]
    # A1's own cache format (from `a1_hc3_adaptive_output.py`) has `ratio` (P_ratio=P_model/P_true),
    # not `T` -- convert: T = 1/sqrt(ratio), matching this project's own T(k)=sqrt(P_true/P_model).
    p2 = CACHE_DIR / f"{tag}.npz"
    if p2.exists():
        d = onp.load(p2)
        T = 1.0 / onp.sqrt(d["ratio"])
        return d["k"], T
    return None


def main():
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    curves = []
    for tag, label in ARMS:
        if label is None:
            continue
        out = load(tag)
        if out is None:
            print(f"[skip] {tag} not found")
            continue
        k, T = out
        curves.append((k, T, label))

    colors = color_sequence(len(curves))
    for (k, T, label), color in zip(curves, colors):
        ax.semilogx(k, T - 1, label=label, color=color, lw=1.5)

    ax.axhline(0.0, color="k", alpha=0.35)
    ax.axhline(0.01, color="grey", linestyle="--", alpha=0.55)
    ax.axhline(-0.01, color="grey", linestyle="--", alpha=0.55)
    ax.axvline(1.6085 / 2, color="grey", linestyle=":", alpha=0.4)  # k_Nyquist/2, this project's
                                                                   # own "quote to here" convention
    ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$T(k) - 1 = \sqrt{P_{\rm true}/P_{\rm model}} - 1$")
    ax.text(0.02, 0.97, r"Quijote fiducial, $z=0$" + "\n" + r"$1\,h^{-1}\mathrm{Gpc}$, whole box",
           transform=ax.transAxes, va="top", fontsize=10)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    ax.set_xlim(k[0] if len(curves) else 0.005, 1.7)

    fig.tight_layout()
    out_path = RESULTS_DIR / "spectral_ratio_all_arms"
    savefig_both(fig, str(out_path))
    print(f"Saved {out_path}.{{pdf,png}}")
    print("DONE")


if __name__ == "__main__":
    main()
