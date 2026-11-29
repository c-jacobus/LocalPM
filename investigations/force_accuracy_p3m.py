"""Force law of our force WITH the all-pairs correction (P3M-in-halos, hyppm/gravity/pp_list.py) against production, DISCO-DJ and
Gadget-4 (2026-11-19, user: "build the faster pair-list kernel, try and gate this on all metrics, relative to prod at 1x and 2x force
mesh"; P3M_HALO_CORRECTION_DESIGN.md sec 12). Same point-mass test as force_accuracy_codes.py, same style.

1x: the point-mass samples of our C = 512 production tile (force_accuracy_codes.py ours, FA_TAG=_c512) plus the pair correction for the
source-test pair, Delta_F(r) r_hat (pp.load_table of the 1x operator's measured pair force, eps / r_cut as the harness runs, window 1).
2x: the 2x operator's measured mean radial pair force (pp_phase0_pairforce.py PP_DX=dx/2 PP_ALPHA=3.6: radial means only, no
per-sample vectors) and the same plus Delta_F.  -> code-comp/force_accuracy_p3m.{pdf,png}, results/force_accuracy_p3m.json
"""
import json
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
ARR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/force_accuracy")
DX = 1000.0 / 512


def corr_1x(eps, rc_dx, soft=""):
    """the 1x point-mass samples (production, or the soft split SR_SOFT=soft) + the pair correction for that operator's measured table"""
    from hyppm.gravity import pp as PPM
    r_ext, dF_ext, rc, _ = PPM.load_table(REPO / "results" / (f"pp_pairforce_dx1.9531_soft{soft}.json" if soft else "pp_pairforce_dx1.9531.json"),
                                          eps, r_cut=rc_dx * DX)
    z = onp.load(ARR / (f"force_accuracy_ours_soft{soft}.npz" if soft else "force_accuracy_ours_c512.npz"))
    d, F, Fe = z["d"], z["F"], z["Fex"]
    r = onp.linalg.norm(d, axis=-1)
    u = d / r[:, None]                                            # source -> test
    f = onp.interp(r * DX, r_ext, dF_ext, right=0.0) / DX        # cell units, as F
    return d, F + f[:, None] * u, Fe


def binned(d, F, Fe, edges, stat="mean"):
    r = onp.linalg.norm(d, axis=-1)
    rad = (F * Fe).sum(-1) / (Fe ** 2).sum(-1)
    err = onp.linalg.norm(F - Fe, axis=-1) / onp.linalg.norm(Fe, axis=-1)
    idx = onp.digitize(r, edges) - 1
    f = lambda v, p=None: onp.array([(v[idx == b].mean() if p is None else onp.percentile(v[idx == b], p)) if (idx == b).any() else onp.nan
                                     for b in range(len(edges) - 1)])
    return f(rad), f(err), f(rad, 16), f(rad, 84), f(err, 16), f(err, 84)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2})
    RED = "#c8102e"
    edges = onp.geomspace(0.05, 100.0, 81)
    rc_ = onp.sqrt(edges[1:] * edges[:-1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.6), dpi=300, gridspec_kw=dict(wspace=0.36))
    out = {}
    sets = []
    z = onp.load(ARR / "force_accuracy_ours_c512.npz"); sets.append(("Ours, 1x", (z["d"], z["F"], z["Fex"]), RED, (0, (1.5, 1.5)), 1.4, False))
    sets.append(("Ours, 1x + pairs ($\\epsilon$ 0.2)", corr_1x(0.2, 2.0), RED, (0, (5, 2)), 1.8, False))
    import os
    for sft, rcd, col in (("0.5", 3.0, "#e07a1f"), ("1.0", 4.0, RED)):
        if (ARR / f"force_accuracy_ours_soft{sft}.npz").exists():
            sets.append((f"Ours, 1x soft {sft} + pairs ($r_c$ {rcd:g})", corr_1x(0.2, rcd, sft), col, "-", 2.6 if sft == "1.0" else 1.8, sft == "1.0"))
    for tag, lab, col, ls in (("discodj", "DISCO-DJ, 1x", "0.15", (0, (9, 3))), ("gadget", "Gadget-4 TreePM", "0.65", "-")):
        z = onp.load(ARR / f"force_accuracy_{tag}.npz"); sets.append((lab, (z["d"], z["F"], z["Fex"]), col, ls, 1.2 if tag == "gadget" else 1.7, False))
    for lab, (d, F, Fe), col, ls, lw, band in sets:
        rad, err, r16, r84, e16, e84 = binned(d, F, Fe, edges)
        if band:
            a1.fill_between(rc_, r16, r84, color=col, alpha=0.12, lw=0)
            a2.fill_between(rc_, e16, e84, color=col, alpha=0.12, lw=0)
        a1.semilogx(rc_, rad, color=col, ls=ls, lw=lw, label=lab)
        a2.loglog(rc_, err, color=col, ls=ls, lw=lw, label=lab)
        out[lab] = dict(r=rc_.tolist(), rad_mean=rad.tolist(), err_mean=err.tolist())
    # 2x mesh: radial means of the measured 2x pair force, alone and + Delta_F (eps 0.2, r_cut 1.5 dx)
    from hyppm.gravity import pp as PPM
    c2 = json.load(open(REPO / "results" / "pp_pairforce_dx0.9766_a3.6.json"))
    rr = onp.array([q["r"] for q in c2["rows"]]); fpm = onp.array([q["F_PM_pair"] for q in c2["rows"]])
    gm = c2["gm_analytic"]; fN = -gm / rr ** 2
    r_ext, dF_ext, _, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx0.9766_a3.6.json", 0.2, r_cut=1.5 * DX)
    a1.semilogx(rr / DX, fpm / fN, color="#5b8bd9", ls="-", lw=1.4, label="Ours, 2x")
    a1.semilogx(rr / DX, (fpm + onp.interp(rr, r_ext, dF_ext, right=0.0)) / fN, color="#5b8bd9", ls=(0, (5, 2)), lw=1.8, label="Ours, 2x + pairs ($\\epsilon$ 0.2)")
    out["Ours, 2x (radial mean)"] = dict(r=(rr / DX).tolist(), rad_mean=(fpm / fN).tolist())
    for v, s_, a_ in ((1.0, "-", 0.35), (1.01, "--", 0.6), (0.99, "--", 0.6)):
        a1.axhline(v, color="k" if v == 1 else "grey", ls=s_, alpha=a_, lw=0.8 if v == 1 else 0.6)
    for v in (1e-2, 1e-3):
        a2.axhline(v, color="grey", ls="--", alpha=0.6, lw=0.6)
    for ax in (a1, a2):
        ax.set_xlim(0.1, 100.0); ax.set_box_aspect(1)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(r"$r \;/\; \Delta x$" + "    " + r"($\Delta x = 1.95\,h^{-1}$Mpc)", fontsize=13)
    a1.set_ylim(0.0, 1.12); a1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_ylabel(r"$F_{\mathrm{radial}}\,/\,F_{\mathrm{Newton}}$")
    a2.set_ylim(1e-7, 2.0)
    a2.set_ylabel(r"$|\mathbf{F} - \mathbf{F}_{\mathrm{Newton}}|\,/\,|\mathbf{F}_{\mathrm{Newton}}|$")
    a1.set_title("Radial force (mean)", loc="left", fontsize=11)
    a2.set_title("Force error (mean, 16-84%), 1x mesh", loc="left", fontsize=11)
    a1.legend(loc="lower right", frameon=False, fontsize=8.5, handlelength=2.8)
    a2.legend(loc="lower right", frameon=False, fontsize=8.5, handlelength=2.8)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "code-comp" / f"force_accuracy_p3m.{ext}", bbox_inches="tight", pad_inches=0.03, dpi=300)
    (REPO / "results" / "force_accuracy_p3m.json").write_text(json.dumps(out, indent=1))
    print("saved code-comp/force_accuracy_p3m.{pdf,png}")


if __name__ == "__main__":
    main()
