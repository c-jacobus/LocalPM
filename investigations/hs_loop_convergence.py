"""Sec 60: how fast, and how far, the optimization loop converges -- against the posterior-mean ceiling.

Reads the per-snapshot NARROW-shell `r` that `hs_collapse_anneal.py` now records (`narrow_r`, and
`wide_r_rb`, the Rao-Blackwellised wide-shell `r`), divides by the ceiling `sqrt(rA)` of the
unconditional L = 40 chains (sec 58.9, via `hs_heldmode_rb.py`'s JSON), and prints/plots
`r / ceiling` against iteration. By the tower property that ratio is the estimate's correlation
with the posterior mean itself (sec 60.1), so 1.0 is the target and nothing can exceed it except by
shell noise.

usage: python hs_loop_convergence.py [TAG ...]    (TAG = SMOOTH_SUFFIX of the runs, default s60)
"""
import json
import sys
from pathlib import Path

import numpy as np

from hs_plot_statplots_style import FIG, plt          # house rcParams (serif, inward ticks)

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RJ = Path(__file__).resolve().parent.parent / "results"
NE = [0.0251076, 0.0348655, 0.0484158, 0.0672322, 0.0933615, 0.1296459, 0.1800318, 0.25, 0.30,
      0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.90, 1.10]
PANELS = [5, 7, 9, 11, 12, 13]                         # 0.13-0.18, 0.25-0.30, ..., 0.55-0.60
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]  # slots 1-5, 7
STYLES = ["-", "--", "-.", ":", "-", "--"]


def load(dirname):
    p = R / dirname / "meta.json"
    if not p.exists():
        return None
    m = json.load(open(p))
    rows = [e for e in m["meta"] if "narrow_r" in e]
    return m, rows


def main():
    tags = sys.argv[1:] or ["s60"]
    arms = []
    for tag in tags:
        for seed, sfx in ((0, tag), (1, f"t1_{tag}")):
            for d, lab in ((f"hs_collapse_anneal_tslavedfull_freezeslide1rswf0_kf0.6_{sfx}",
                            "c=1, band to 0.6"),
                           (f"hs_collapse_anneal_tslavedfull_freezeslide1rswf0cap0.6_kf1.2_{sfx}",
                            "cap 0.6, band to 1.2"),
                           (f"hs_collapse_anneal_tslavedfull_freezeslide1rswf0cap0.6_kf1.2_{sfx}_i100",
                            "cap 0.6, band to 1.2, 100 its"),
                           (f"hs_collapse_anneal_tblur_freezeslide1rswf0cap0.6_kf1.2_{sfx}",
                            "tblur, cap 0.6, band to 1.2"),
                           (f"hs_collapse_anneal_tblur_freezeslide1rswf0cap0.6_kf1.2_{sfx}_mwf",
                            "tblur, cap, WF linear-response mass"),
                           (f"hs_collapse_anneal_tblur_freezeslide1rswf0cap0.6_kf1.2_{sfx}_matwf",
                            "tblur, cap, Fisher measured at WF"),
                           (f"hs_collapse_anneal_tblur_freezeslide1rswf0cap0.6_kf1.2_{sfx}_matwf_i100",
                            "tblur, cap, Fisher at WF, 100 its")):
                got = load(d)
                if got:
                    arms.append((seed, lab, d, *got))
    out = {}
    for seed, lab, d, m, rows in arms:
        ceil = np.array(json.load(open(RJ / f"HS_HELDMODE_RB_seed{seed}.json"))["ceiling_narrow"])
        cw = json.load(open(RJ / f"HS_HELDMODE_RB_seed{seed}.json"))["ceiling_wide"]
        its = np.array([e["it"] for e in rows])
        rr = np.array([e["narrow_r"] for e in rows])
        ratio = rr / ceil[None, :rr.shape[1]]
        last = rows[-1]
        print(f"\n  seed {seed}  {lab}   ({m['wall_s']:.0f}s, {len(rows)} snapshots)")
        print("    RB wide r      " + " ".join(f"{v:+.3f}" for v in last["wide_r_rb"])
              + "   ceiling " + " ".join(f"{v:.3f}" for v in cw))
        print("    narrow r/ceil  " + " ".join(
            f"{NE[i]:.2f}:{ratio[-1, i]:.2f}" for i in range(4, 14)))
        # iterations to reach 0.9 of the ceiling, per narrow shell
        reach = {}
        for i in PANELS:
            ok = np.where(ratio[:, i] >= 0.9)[0]
            reach[f"{NE[i]:.2f}-{NE[i+1]:.2f}"] = int(its[ok[0]]) if len(ok) else None
        print("    first it >= 0.9 x ceiling: " + "  ".join(f"{k}: {v}" for k, v in reach.items()))
        out[f"seed{seed}|{lab}"] = dict(dir=d, wall_s=m["wall_s"], it=its.tolist(),
                                        ratio=ratio.tolist(), rb_wide=last["wide_r_rb"],
                                        ceiling_wide=cw, reach_0p9=reach)
    json.dump(out, open(RJ / "HS_LOOP_CONVERGENCE.json", "w"), indent=1)

    for seed in (0, 1):
        sel = [a for a in arms if a[0] == seed]
        if not sel:
            continue
        fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
        for ax, i in zip(axs.ravel(), PANELS):
            ceil = np.array(json.load(open(RJ / f"HS_HELDMODE_RB_seed{seed}.json"))
                            ["ceiling_narrow"])
            for j, (_, lab, _, m, rows) in enumerate(sel):
                its = [e["it"] for e in rows]
                ax.plot(its, [e["narrow_r"][i] / ceil[i] for e in rows], STYLES[j % 6],
                        color=COLORS[j % 6], lw=2, label=lab)
            ax.axhline(1.0, color="0.6", lw=1, ls="--")
            ax.set_title(f"$k = {NE[i]:.2f}-{NE[i+1]:.2f}\\ h\\,$Mpc$^{{-1}}$", fontsize=11)
            ax.set_ylim(-0.05, 1.12)
        for ax in axs[1]:
            ax.set_xlabel("iteration")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$r(\hat x, x)\,/\,r(m, x)$")
        axs[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
        fig.suptitle(f"optimization loop from the Wiener start: correlation with the posterior "
                     f"mean, narrow shells (truth seed {seed})", fontsize=12)
        fig.tight_layout()
        fn = FIG / f"hs_loop_convergence_seed{seed}.png"
        fig.savefig(fn, dpi=140)
        print(f"  wrote {fn}")


if __name__ == "__main__":
    main()
