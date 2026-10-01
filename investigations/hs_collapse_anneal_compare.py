"""Anneal vs its two controls on the collapse-only galaxy mock: phase recovery per shell.

Reads the three runs' `meta.json` (written in `heft_smooth_ns_movie`'s own format) and reports the
initial-field `cos(dphi)`, `A = sqrt(P_fit/P_true)` and `r` per fixed physical shell -- the
reference's own diagnostics, never a widening-band minimum (sec 27.2 rule 7) -- at the final
iterate, plus the trajectories in the KALEIDO `Stat_Plots` house style.

Arms: `tslavedfull` (the anneal), `fixed` (s = 8, k_max = k_Nyq/4, the reference's control) and
`flat` (s = 8, full band from iteration 0, sec 27.4's control).
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import hs_plot_statplots_style as SP

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
ARMS = [("tslavedfull", "anneal (blur shrinks)", SP.COL[3], "-"),
        ("fixed", r"control: $s=8$, $k_{\max}=k_{\rm Nyq}/4$", "0.55", "--"),
        ("flat", r"control: $s=8$, full band", SP.COL[1], "-")]
HEFT_REF = [0.988, 0.943, 0.737, 0.276]      # LADDER_RESULTS sec 9 / PHASE 27.1, HEFT mock


def ini_shells(meta, k_edges, kb_cen):
    """Shell-aggregate the per-kbin initial-field r/pk onto the 5 physical shells is NOT done here:
    cos(dphi) per physical shell is stored directly by the runner (`meta['cos']`)."""
    return meta["cos"]


def main():
    res = {}
    for mode, lab, c, ls in ARMS:
        p = RUNS / f"hs_collapse_anneal_{mode}" / "meta.json"
        if not p.exists():
            print(f"  [{mode}] not finished")
            continue
        M = json.load(open(p))
        res[mode] = M
    if not res:
        return
    any_m = next(iter(res.values()))
    ke = any_m["k_edges"]
    shells = [f"{ke[i]:.3f}-{ke[i+1]:.3f}" for i in range(len(ke) - 1)]

    print(f"\n  final initial-field cos(dphi) per shell  ({' | '.join(shells)})")
    for mode, lab, c, ls in ARMS:
        if mode in res:
            fin = res[mode]["meta"][-1]
            print(f"  {mode:<12s} it={fin['it']:>4d}  -lnP={fin['nlp']:.6e}  "
                  + "  ".join(f"{v:+.4f}" for v in fin["cos"]))
    print(f"  {'HEFT ref':<12s} (sec 27.1, a DIFFERENT mock)      "
          + "  ".join(f"{v:+.4f}" for v in HEFT_REF))

    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.4), dpi=300, sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for j in range(4):
        a = ax[j]
        for mode, lab, c, ls in ARMS:
            if mode not in res:
                continue
            fr = res[mode]["meta"]
            it = np.array([m["it"] for m in fr])
            cv = np.array([m["cos"][j] for m in fr])
            a.plot(np.maximum(it, 0), cv, color=c, ls=ls, lw=2.0)
        a.axhline(HEFT_REF[j], color="0.8", lw=1.0, ls=":")
        a.set_title(rf"${ke[j]:.3f} < k < {ke[j+1]:.3f}$", fontsize=11.5)
        a.set_xlabel("iteration")
        a.tick_params(which="both", direction="in", top=True, right=True)
        a.set_ylim(-0.1, 1.02)
    ax[0].set_ylabel(r"$\cos\Delta\phi$  (initial field)")
    ax[0].legend(handles=[Line2D([0], [0], color=c, ls=ls, lw=2.0, label=lab)
                          for _, lab, c, ls in ARMS] +
                 [Line2D([0], [0], color="0.8", ls=":", lw=1.0,
                         label="HEFT anneal, HEFT mock (ref.)")],
                 frameon=False, loc="lower right", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(SP.FIG / f"hs_collapse_anneal_shells.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {SP.FIG / 'hs_collapse_anneal_shells.png'}")


if __name__ == "__main__":
    main()
