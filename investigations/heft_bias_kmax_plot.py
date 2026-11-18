"""REALISTIC_HALO_MODEL.md 7.43: the HEFT + FoG bias terms vs the likelihood cutoff k_max, with 1-sigma errors, from the
biasscan JSONs (lightcone_map_sharded LA_DIAG=biasscan, `plain` variant). Small multiples: one row per sample, one column
per parameter (c_1, c_delta, c_delta2, c_s2, c_lap, f_s, sigma_1); TSC and CIC dynamics overlaid where both exist.
Errors as stored by the scan: c from the profiled Fisher at the best (f_s, sigma_1) -- CONDITIONAL on them, noise-only
(no model error); f_s its Delta chi^2 = 1 profile range; sigma_1 the profile curvature (NaN at a grid edge).
    python heft_bias_kmax_plot.py OUT 'ROW_LABEL:TSC_TAG[:CIC_TAG]' [...]   -> figures/OUT.png"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
COL = {"TSC": "#2a78d6", "CIC": "#eb6834"}            # reference categorical slots 1, 2 (validated pair)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PAR = [("c_1", r"$c_1$"), ("c_delta", r"$c_\delta$"), ("c_delta2", r"$c_{\delta^2}$"), ("c_s2", r"$c_{s^2}$"),
       ("c_lap", r"$c_{\nabla^2}$ [(Mpc/h)$^2$]"), ("f_s", r"$f_s$"), ("sigma_1", r"$\sigma_1$ [Mpc/h]")]


def load(tag):
    d = json.load(open(RES / f"heft_biasscan_{tag}.json"))
    rows = d["variants"]["plain"]
    k = np.array([r["kmax"] for r in rows])
    out = {"k": k}
    c = np.array([r["c"][:5] for r in rows]); ce = np.array([r["c_err"][:5] for r in rows])
    for i, (n, _) in enumerate(PAR[:5]):
        out[n] = (c[:, i], c[:, i] - ce[:, i], c[:, i] + ce[:, i])
    fs = np.array([r["f_s"] for r in rows]); f68 = np.array([r["f_s_68"] for r in rows])
    out["f_s"] = (fs, f68[:, 0], f68[:, 1])
    sg = np.array([r["sigma_1"] for r in rows]); se = np.array([r["sigma_1_err"] for r in rows], float)
    out["sigma_1"] = (sg, sg - np.nan_to_num(se), sg + np.nan_to_num(se))
    return out


def main(out, specs):
    rows = []
    for sp in specs:
        lab, *tags = sp.split(":")
        rows.append((lab, {dyn: load(t) for dyn, t in zip(("TSC", "CIC"), tags) if (RES / f"heft_biasscan_{t}.json").exists()}))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axs = plt.subplots(len(rows), len(PAR), figsize=(2.55 * len(PAR), 2.25 * len(rows) + 0.6), squeeze=False)
    for r, (lab, dd) in enumerate(rows):
        for j, (n, tex) in enumerate(PAR):
            ax = axs[r, j]
            for dyn, d in dd.items():
                v, lo, hi = d[n]
                ax.fill_between(d["k"], lo, hi, color=COL[dyn], alpha=0.18, lw=0)
                ax.plot(d["k"], v, color=COL[dyn], lw=2, marker="o", ms=3, label=dyn)
            ax.axvline(0.2, color=MUTED, lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4", "0.8"])
            ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            # clip the y range to the k_max >= 0.075 points (the lowest bins' errors are huge and would flatten the panel)
            vals = [x for d in dd.values() for x, kk in zip(np.concatenate([d[n][1], d[n][2]]), np.concatenate([d["k"], d["k"]]))
                    if kk >= 0.075 and np.isfinite(x)]
            if vals:
                lo_, hi_ = min(vals), max(vals); pad = 0.08 * (hi_ - lo_ + 1e-9)
                if n == "sigma_1":                      # an unconstrained sigma_1 (f_s ~ 0) has edge-of-grid errors
                    lo_, hi_ = max(lo_, 0.0), min(hi_, 14.0)
                if n == "f_s":
                    lo_, hi_ = 0.0, 1.0
                ax.set_ylim(lo_ - pad, hi_ + pad)
            if r == 0:
                ax.set_title(tex, fontsize=10)
            if r == len(rows) - 1:
                ax.set_xlabel(r"$k_{\max}$ [h/Mpc]")
            if j == 0:
                ax.set_ylabel(lab, fontsize=10, fontweight="bold")
    h, l = [], []
    for ax in axs.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, [f"{x} N-body" for x in l], loc="upper right", ncol=len(l), frameon=False, fontsize=9)
    fig.suptitle("HEFT + FoG bias terms vs likelihood cutoff k_max (Abacus true ICs, production forward); band = 1 sigma "
                 "(c: conditional on f_s, sigma_1); dashed = held k_max 0.2", fontsize=9.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / f"{out}.png", dpi=150)
    print("->", FIG / f"{out}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
