"""REALISTIC_HALO_MODEL.md 7.50: the HEFT + FoG bias terms vs k_max with c_1 HELD AT 1 (mean-subtracted basis, data at mean 1) against
the 7.43 FREE-c_1 fits (raw basis, data at the scan's gbar) put in the same convention. The raw basis' O_delta2, O_s2 carry their
Gaussian means, so the free fit's c_1 absorbs w_d2 c_d2 <d^2> + w_s2 c_s2 <s^2> (w = D^p, the operators' growth weights at the
snapshot); c_1' = c_1 + those, and every coefficient divided by c_1' is the free fit in the "1 = 1" convention (b_i = c_i / c_1').
The c_lap error is the free fit's divided by c_1' (its covariance with c_1 is ignored: a guide, not an exact transform).
    python heft_bias_c1fix_compare.py OUT 'LABEL:FIXED_TAG:FREE_TAG:Z' [...]   -> figures/OUT.png"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"fixed": "#2a78d6", "free": "#eb6834"}
MS = json.load(open(RES / "heft_meansub_constants_abacus.json"))
OM = (0.12 + 0.0006442 + 0.02237) / 0.6736 ** 2            # Abacus c000
PAR = [("c_delta", 1, r"$c_\delta$"), ("c_delta2", 2, r"$c_{\delta^2}$"), ("c_s2", 3, r"$c_{s^2}$"),
       ("c_lap", 4, r"$c_{\nabla^2}$ [(Mpc/h)$^2$]"), ("f_s", None, r"$f_s$"), ("sigma_1", None, r"$\sigma_1$ [Mpc/h]")]


def growth(z):
    """linear growth D(a) / D(1) for flat LCDM (Heath integral)."""
    E = lambda a: np.sqrt(OM / a ** 3 + 1 - OM)
    D = lambda a: 2.5 * OM * E(a) * quad(lambda x: 1.0 / (x * E(x)) ** 3, 0, a)[0]
    return D(1 / (1 + z)) / D(1.0)


def rows(tag):
    return json.load(open(RES / f"heft_biasscan_{tag}.json"))["variants"]["plain"]


def main(out, specs):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axs = plt.subplots(len(specs), len(PAR), figsize=(2.6 * len(PAR), 2.3 * len(specs) + 0.7), squeeze=False)
    summary = {}
    for r, sp in enumerate(specs):
        lab, tfix, tfree, z = sp.split(":")
        g = growth(float(z)); w2 = g ** 2
        Rf, Rr = rows(tfix), rows(tfree)
        k_f = np.array([x["kmax"] for x in Rf]); k_r = np.array([x["kmax"] for x in Rr])
        cf = np.array([x["c"][:5] for x in Rf]); ef = np.array([x["c_err"][:5] for x in Rf])
        cr = np.array([x["c"][:5] for x in Rr]); er = np.array([x["c_err"][:5] for x in Rr])
        c1p = cr[:, 0] + w2 * cr[:, 2] * MS["m_d2"] + w2 * cr[:, 3] * MS["m_s2"]
        br, ebr = cr / c1p[:, None], er / np.abs(c1p)[:, None]
        i2 = int(np.argmin(np.abs(k_f - 0.2)))
        summary[lab] = dict(growth=g, fixed_at_0p2=dict(zip(["c_1", "c_delta", "c_delta2", "c_s2", "c_lap"], cf[i2].tolist())),
                            free_converted_at_0p2=dict(zip(["c_1", "c_delta", "c_delta2", "c_s2", "c_lap"], br[i2].tolist())),
                            free_c1prime_at_0p2=float(c1p[i2]))
        for j, (nm, ic, tex) in enumerate(PAR):
            ax = axs[r, j]
            if ic is not None:
                for (k, v, e, key, lb) in ((k_f, cf[:, ic], ef[:, ic], "fixed", "c_1 held at 1"),
                                           (k_r, br[:, ic], ebr[:, ic], "free", "c_1 free (7.43), / c_1'")):
                    ax.fill_between(k, v - e, v + e, color=COL[key], alpha=0.18, lw=0)
                    ax.plot(k, v, color=COL[key], lw=2, marker="o", ms=3, label=lb)
                vals = np.concatenate([(cf[:, ic] + s * ef[:, ic])[k_f >= 0.075] for s in (-1, 1)] +
                                      [(br[:, ic] + s * ebr[:, ic])[k_r >= 0.075] for s in (-1, 1)])
                lo, hi = np.nanmin(vals), np.nanmax(vals); pad = 0.08 * (hi - lo + 1e-9); ax.set_ylim(lo - pad, hi + pad)
            else:
                for (R_, key, lb) in ((Rf, "fixed", "c_1 held at 1"), (Rr, "free", "c_1 free (7.43)")):
                    k = np.array([x["kmax"] for x in R_]); v = np.array([x[nm] for x in R_])
                    ax.plot(k, v, color=COL[key], lw=2, marker="o", ms=3, label=lb)
                ax.set_ylim((0, 1) if nm == "f_s" else (0, 14))
            ax.axvline(0.2, color=MUTED, lw=0.8, ls="--"); ax.set_xscale("log")
            ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4", "0.8"])
            ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            if r == 0:
                ax.set_title(tex, fontsize=10)
            if r == len(specs) - 1:
                ax.set_xlabel(r"$k_{\max}$ [h/Mpc]")
            if j == 0:
                ax.set_ylabel(lab, fontsize=10, fontweight="bold")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("HEFT + FoG bias terms vs k_max with c_1 held at 1 (literature convention) vs the free-c_1 fit rescaled to it "
                 "(Abacus true ICs, production forward); dashed = k_max 0.2", fontsize=9.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / f"{out}.png", dpi=150)
    (RES / f"{out}.json").write_text(json.dumps(summary, indent=1))
    print("->", FIG / f"{out}.png", RES / f"{out}.json")
    for k, v in summary.items():
        print(k, "k_max 0.2  fixed:", {a: round(b, 3) for a, b in v["fixed_at_0p2"].items()})
        print(" " * len(k), "           free / c1':", {a: round(b, 3) for a, b in v["free_converted_at_0p2"].items()}, f"(c1' {v['free_c1prime_at_0p2']:.3f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
