"""Halo mass function vs particle resolution on Quijote HR sim 0 (2026-11-20, user: "what can be done about the lower-mass halos? can we
try a 1024 particle resolution with 1x and 2x mesh?"; P3M_HALO_CORRECTION_DESIGN.md sec 13.3). Reads results/pp_hmf_hr0.json (pp_hmf.py hr:
FoF b = 0.2 of each run's own spacing, >= 15 particles, haloes centred in the [100, 400]^3 Mpc/h cube) and draws the differential mass function
over the 1024^3 Gadget truth's, per run.  -> code-comp/pp_hr0_res_hmf.{pdf,png}
"""
import json
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
RUNS = [("512$^3$, 1x / 8", "hr0_r512_1x8", "0.6", (0, (1.5, 1.5))), ("512$^3$, 2x / 16", "hr0_r512_2x16", "#5b8bd9", (0, (1.5, 1.5))),
        ("512$^3$, 1x / 16 + pairs", "hr0_r512_pp16", "#c8102e", (0, (1.5, 1.5))),
        ("1024$^3$, 1x / 8", "hr0_r1024_1x8", "0.6", "-"), ("1024$^3$, 2x / 16", "hr0_r1024_2x16", "#5b8bd9", "-"),
        ("1024$^3$, 1x / 16 + pairs", "hr0_r1024_pp16", "#c8102e", "-")]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    plt.rcParams.update({"axes.labelsize": 13, "axes.titlesize": 11, "legend.fontsize": 9, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    d = json.load(open(REPO / "results" / "pp_hmf_hr0.json"))
    me = onp.asarray(d["meta"]["m_edges"]); mc = onp.sqrt(me[1:] * me[:-1])
    t = d["models"]["hr0_truth"]
    td = onp.asarray(t["diff"], float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=250, gridspec_kw=dict(wspace=0.3))
    a1.loglog(mc[td > 0], td[td > 0] / t["volume"] / onp.log(me[1:] / me[:-1])[td > 0], color="k", lw=1.0, label="Quijote 1024$^3$ (Gadget)")
    out = {}
    for lab, tag, col, ls in RUNS:
        if tag not in d["models"]:
            continue
        r = d["models"][tag]
        md = onp.asarray(r["diff"], float)
        mmin = 15 * r["m_p"]                                      # this run's own 15-particle floor
        ok = (td > 20) & (me[:-1] >= mmin)
        a1.loglog(mc[ok], md[ok] / r["volume"] / onp.log(me[1:] / me[:-1])[ok], color=col, ls=ls, lw=1.6, label=lab)
        a2.semilogx(mc[ok], md[ok] / td[ok], color=col, ls=ls, lw=1.6, label=lab)
        out[lab] = dict(m=mc[ok].tolist(), ratio=(md[ok] / td[ok]).tolist(), m_floor=mmin)
    a2.axhline(1.0, color="k", alpha=0.35, lw=0.8)
    a2.set_ylim(0, 1.3)
    a1.set_ylabel(r"$dn/d\ln M\ [h^3{\rm Mpc}^{-3}]$"); a2.set_ylabel(r"$n_{\rm model}/n_{\rm Quijote}$ (differential)")
    for a in (a1, a2):
        a.set_xlabel(r"$M\ [h^{-1}M_\odot]$"); a.tick_params(which="both", direction="in", top=True, right=True)
    a1.set_title("FoF mass function, HR sim 0, $(300\\,h^{-1}{\\rm Mpc})^3$", loc="left")
    a2.set_title("Ratio to the 1024$^3$ truth (each run from its 15-particle floor)", loc="left")
    a2.legend(loc="lower right", frameon=False, fontsize=8.5)
    for ext in ("pdf", "png"):
        plt.savefig(REPO / "code-comp" / f"pp_hr0_res_hmf.{ext}", bbox_inches="tight", pad_inches=0.03)
    (REPO / "results" / "pp_hr0_res_hmf.json").write_text(json.dumps(out, indent=1))
    print("saved code-comp/pp_hr0_res_hmf.png")


if __name__ == "__main__":
    main()
