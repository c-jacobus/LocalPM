"""REALISTIC_HALO_MODEL.md 7.23: HEFT + FoG bias terms inferred at the TRUE ICs on the production aperiodic snapshot run,
as a function of the likelihood cutoff k_max -- one panel per parameter, each on its own y-axis.

    python plot_heft_biasscan.py TAG [CALIB_JSON]   (results/heft_biasscan_TAG.json -> results/heft_biasscan_TAG.{png,pdf})

The dashed line is the same tracer's out-of-sample calibration on the Abacus small boxes (true ICs, periodic forward,
k <= 0.4; abacus_heft_local_calib.py), for reference -- a different forward and box, so agreement is not required.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2, GRID, SERIES = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def main(tag, calib=None):
    d = json.loads((RES / f"heft_biasscan_{tag}.json").read_text())
    rows = d["rows"]
    k = onp.array([r["kmax"] for r in rows])
    c = onp.array([r["c"] for r in rows]); ce = onp.array([r["c_err"] for r in rows])
    fs = onp.array([r["f_s"] for r in rows]); f68 = onp.array([r["f_s_68"] for r in rows])
    sg = onp.array([r["sigma_1"] for r in rows]); se = onp.array([r["sigma_1_err"] for r in rows])
    ref = None
    if calib:
        cj = json.loads(Path(calib).read_text())["fits"]
        ref = cj.get("HEFT_local_FoG") or cj.get("HEFT_local")
    labels = [r"$c_1$  ($O_1$)", r"$c_\delta$", r"$c_{\delta^2}$", r"$c_{s^2}$", r"$c_{\nabla^2\delta}$",
              r"$f_s$  (FoG satellite fraction)", r"$\sigma_1$  [Mpc/$h$]  (FoG width at $a=1$)"]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
    axs = axs.ravel()
    panels = [(c[:, i], ce[:, i]) for i in range(5)] + [(fs, None), (sg, se)]
    for i, (ax, (y, e)) in enumerate(zip(axs, panels)):
        if i == 5:
            ax.fill_between(k, f68[:, 0], f68[:, 1], color=SERIES, alpha=0.15, lw=0)
        if e is not None:
            ok = onp.isfinite(e)
            ax.errorbar(k[ok], y[ok], e[ok], fmt="none", ecolor=SERIES, elinewidth=1.2, capsize=0, alpha=0.7)
        ax.plot(k, y, "-o", color=SERIES, lw=2, ms=5.5, mec="white", mew=1.0)
        if ref is not None:
            rv = ref["coef"][i] if i < 5 else (ref["f_s"] if i == 5 else ref.get("sigma_at_a1", None))
            if rv is not None and not (i == 6 and ref["f_s"] == 0):
                ax.axhline(rv, color=INK2, lw=1.2, ls="--")
        ax.set_title(labels[i], fontsize=10.5, color=INK, loc="left")
        ax.set_xscale("log")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9)
    ax = axs[7]
    ax.plot(k, [r["dchi2_vs_nofog"] for r in rows], "-o", color=SERIES, lw=2, ms=5.5, mec="white", mew=1.0)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_title(r"$\Delta\chi^2$: FoG kernel vs none", fontsize=10.5, color=INK, loc="left")
    ax.set_xscale("log"); ax.grid(color=GRID, lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)
    for a in axs[4:]:
        a.set_xlabel(r"likelihood cutoff $k_{\max}$ [$h\,$Mpc$^{-1}$]", fontsize=9.5, color=INK2)
    note = ("blue: profiled at the TRUE ICs (production aperiodic snapshot forward, Abacus LRG cube, z = 0.5); "
            "bars: Fisher 1$\\sigma$ at fixed FoG ($f_s$: shaded $\\Delta\\chi^2 = 1$)")
    if ref is not None:
        note += "; dashed: Abacus small-box calibration (periodic, k $\\leq$ 0.4)"
    fig.suptitle("HEFT + FoG bias terms vs likelihood cutoff", fontsize=13, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, note, fontsize=8.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"heft_biasscan_{tag}.{ext}", dpi=160, facecolor="white")
    print(f"-> {RES / f'heft_biasscan_{tag}.png'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
