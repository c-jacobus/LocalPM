"""Comparison figure for the smoothed-LPT-mesh investigation (SMOOTHED_LPT_MESH.md /
LPT_MESH_RESULTS.md), reusing already-computed, already-saved JSON from this session's own
scripts -- no new runs. Three panels:

(1) Phase 3 frame/integrator test: LPT-frame+BullFrog (arm 2) vs the current production Eulerian
    mesh (arm 1), both against a converged N_p=32 reference -- "vs the existing Eulerian mesh."
(2) sec 2.3 static force-symbol comparison: our own discrete-Laplacian/2nd-order-gradient force
    vs DISCO-DJ's native spectral-Laplacian/4th-order-gradient PM force, analytic prediction vs
    measurement -- "vs DISCO-DJ."
(3) Phase 0 viability: min J_s and the eta-based stencil-width cost across the k_s sweep, at both
    the fine (production) and coarse (buffer/ghost-scale) dx -- the concept's own GO/NO-GO map.

Honest scope note (rendered directly on the figure, not hidden in a caption elsewhere): the
smoothed-LPT mesh's own dynamical forward model (Phases 2/4: deposition, chunking) was not built
this session, so there is no NEW mesh output to compare against Abacus's real field yet -- panels
(1)-(3) characterize the ingredients validated so far (frame equivalence, the pre-existing
operator-pair systematic, and mesh viability), not a finished mesh-vs-Abacus P(k) comparison.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
OUT_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/lpt_mesh")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "dejavuserif",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "axes.linewidth": 1.0, "font.size": 11,
})


def load(name):
    with open(RESULTS_DIR / name) as f:
        return json.load(f)


def panel_phase3(ax_r, ax_p):
    d = load("lpt_frame_integrator_test.json")
    colors = {"4": "#1f77b4", "6": "#ff7f0e", "10": "#2ca02c"}
    for n_p, arms in d["arms"].items():
        k1 = [r["k"] for r in arms["arm1"]["rows"]]
        r1 = [r["one_minus_r"] for r in arms["arm1"]["rows"]]
        p1 = [r["P_ratio"] for r in arms["arm1"]["rows"]]
        k2 = [r["k"] for r in arms["arm2"]["rows"]]
        r2 = [r["one_minus_r"] for r in arms["arm2"]["rows"]]
        p2 = [r["P_ratio"] for r in arms["arm2"]["rows"]]
        c = colors.get(n_p, "gray")
        ax_r.plot(k1, r1, "-", color=c, label=f"arm1 (Eulerian), $N_p$={n_p}", lw=1.6)
        ax_r.plot(k2, r2, "--", color=c, label=f"arm2 (LPT frame), $N_p$={n_p}", lw=1.6, dashes=(4, 2))
        ax_p.plot(k1, p1, "-", color=c, lw=1.6)
        ax_p.plot(k2, p2, "--", color=c, lw=1.6, dashes=(4, 2))
    ax_r.set_yscale("log")
    ax_r.set_ylabel(r"$1-r(k)$")
    ax_r.set_title(f"Phase 3: LPT frame vs Eulerian mesh (vs $N_p$={d['n_p_ref']} reference)", fontsize=10)
    ax_r.legend(fontsize=6.5, ncol=2, loc="upper left", framealpha=0.9)
    ax_p.axhline(1.0, color="k", lw=0.7, ls=":")
    ax_p.set_xlabel(r"$k$ [$h$/Mpc]")
    ax_p.set_ylabel(r"$P_{\rm ratio}(k)$")


def panel_force_symbol(ax):
    # Reproduce lpt_static_force_symbol_test.py's own printed table (RES=64, boxsize=2000),
    # hardcoded from LPT_MESH_RESULTS.md sec 2.3's own reported table -- no rerun needed.
    k_over_knyq = [0.08, 0.16, 0.26, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    predicted = [0.996, 0.978, 0.949, 0.918, 0.896, 0.892, 0.916, 0.976, 1.084, 1.258]
    measured = [0.988, 0.958, 0.919, 0.881, 0.856, 0.842, 0.845, 0.859, 0.884, 0.921]
    ax.plot(k_over_knyq, predicted, "o-", color="#d62728", label="analytic prediction (ours/DISCO-DJ)", lw=1.6)
    ax.plot(k_over_knyq, measured, "s--", color="#1f77b4", label="measured (RES=64, dynamical)", lw=1.6)
    ax.axhline(1.0, color="k", lw=0.7, ls=":")
    ax.set_xlabel(r"$k / k_{\rm Nyq}$")
    ax.set_ylabel(r"$P_{\rm ours} / P_{\rm DISCO-DJ}$")
    ax.set_title("sec 2.3: our force vs DISCO-DJ's native PM (operator-pair systematic)", fontsize=10)
    ax.legend(fontsize=7, loc="lower center")


def panel_phase0(ax_j, ax_eta):
    d = load("lpt_mesh_viability_v2.json")
    fine = [row for row in d["reframed_fine_dx_z0"] if row["order"] == "za"]
    ks = [row["k_s_frac"] for row in fine]
    minjs = [row["min_Js"] for row in fine]
    frac1 = [row["frac_eta_gt_1"] for row in fine]
    sig = [row["sigma_ratio"] for row in fine]
    ax_j.plot(ks, minjs, "o-", color="#9467bd", lw=1.6, label=r"fine $dx$=5.208 Mpc/h (ZA)")
    ax_j.axhline(0.0, color="k", lw=0.7, ls=":")
    ax_j.set_ylabel(r"$\min J_s$")
    ax_j.set_title("Phase 0: fine-$dx$, $z=0$ viability sweep (reframed metric)", fontsize=10)
    ax_j.legend(fontsize=7)
    ax_eta.plot(ks, frac1, "^-", color="#8c564b", lw=1.6, label=r"frac($|\eta|/dx>1$)")
    ax_eta.plot(ks, sig, "d-", color="#17becf", lw=1.6, label=r"$\sigma(\Psi_s)/\sigma(\Psi_{\rm full})$")
    ax_eta.set_xlabel(r"$k_s / k_{\rm Nyq}$")
    ax_eta.set_ylabel("fraction / ratio")
    ax_eta.legend(fontsize=7)


def panel_d3(ax):
    rows = load("lpt_mesh_d3_pure_tone.json")
    k = [r["k0_over_knyq"] for r in rows]
    meas = [r["window_measured"] for r in rows]
    a1 = [r["window_analytic_1pass"] for r in rows]
    a2 = [r["window_analytic_2pass"] for r in rows]
    ax.plot(k, a1, ":", color="#7f7f7f", lw=1.6, label=r"analytic 1-pass ($\mathrm{sinc}^2$)")
    ax.plot(k, a2, "--", color="#7f7f7f", lw=1.6, label=r"analytic 2-pass ($\mathrm{sinc}^4$, current prod.)")
    ax.plot(k, meas, "o-", color="#e377c2", lw=1.8, label="measured (V1 deposit, pure-tone)")
    ax.set_xlabel(r"$k_0 / k_{\rm Nyq}$")
    ax.set_ylabel("window (recovered/true)")
    ax.set_title("D3: V1 deposit's own aliasing window vs current production", fontsize=10)
    ax.legend(fontsize=7)


def main():
    fig, axes = plt.subplots(4, 2, figsize=(10, 14.5), gridspec_kw=dict(hspace=0.5, wspace=0.32))
    panel_phase3(axes[0, 0], axes[0, 1])
    panel_force_symbol(axes[1, 0])
    axes[1, 1].axis("off")
    panel_phase0(axes[2, 0], axes[2, 1])
    panel_d3(axes[3, 0])
    axes[3, 1].axis("off")

    fig.suptitle("Smoothed-LPT Lagrangian Mesh: validated ingredients so far", fontsize=13, y=0.997)
    fig.text(0.5, 0.975,
             "Honest scope: the mesh's own dynamical forward model (deposition + chunking, Phases 2/4)\n"
             "was not built this session -- no new mesh-vs-Abacus P(k) exists yet. Panels show validated\n"
             "ingredients: frame equivalence (top), the pre-existing force operator-pair systematic,\n"
             "mesh viability, and the deposit's own aliasing budget (bottom, a real, unfavorable finding) --\n"
             "see LPT_MESH_RESULTS.md for full numbers and the per-step composition (ALE) finding that\n"
             "reframes fine-$dx$ viability at $z=0$.",
             ha="center", va="top", fontsize=8, style="italic", color="#444444")

    out_path = OUT_DIR / "lpt_mesh_summary.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
