"""Figure of the zoom suite (zoom_suite.py compare -> results/zoom_suite.json): every arm against the Quijote truth inside the zoom's
science window -- power and phases per k shell -- and the wall time of one forward (and gradient, where a code has one).
-> code-comp/zoom_suite_accuracy_cost.png / .pdf"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyppm.plotting.style import use_prd_style
from hyppm.balance_cmaps import balance_red, balance_blue

use_prd_style()
R = json.load(open(REPO / "results" / "zoom_suite.json"))
WIN = os.environ.get("ZS_WIN", "apron150")
red, blue = balance_red().to_mpl(), balance_blue().to_mpl()
STY = {"ours nested (256 + 512 zoom)": dict(c=red(0.55), ls="-", lw=1.6), "ours uniform 512": dict(c=red(0.3), ls="--", lw=1.0),
       "ours nested np16": dict(c=red(0.75), ls="-", lw=1.1), "ours nested 2x mesh": dict(c=red(0.9), ls="-", lw=1.1), "ours nested 2x mesh, 24 steps from a = 0.05": dict(c=red(0.9), ls="--", lw=1.4),
       "Gadget-4 TreePM zoom": dict(c=blue(0.35), ls="-", lw=1.4), "RAMSES AMR zoom": dict(c=blue(0.7), ls="-", lw=1.4),
       "Gadget-4 PM-only zoom": dict(c=blue(0.5), ls=":", lw=1.2)}
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
for name, a in R["arms"].items():
    sh = a["windows"][WIN]["shells"]
    k = [onp.sqrt(s["k_lo"] * s["k_hi"]) for s in sh]
    ax[0].semilogx(k, [100 * s["P_ratio_minus_1"] for s in sh], label=name, **STY.get(name, {}))
    ax[1].loglog(k, [max(s["one_minus_r"], 1e-7) for s in sh], **STY.get(name, {}))
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_ylim(-30, 5)
ax[0].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); ax[0].set_ylabel(r"$P / P_{\rm truth} - 1\ [\%]$")
ax[1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); ax[1].set_ylabel(r"$1 - r$ (vs truth)")
ax[0].legend(frameon=False, fontsize=7.5, loc="lower left")
# cost: wall seconds of one forward (solid) and one gradient (hatched) on this node
C = R["cost"]
rows = []
lab = {"nested": "ours nested\n(4 GPUs)", "uni512": "ours uniform 512\n(4 GPUs)", "nestednp16": "ours nested, 16 steps\n(4 GPUs)",
       "nestedmf2": "ours nested, 2x mesh\n(4 GPUs)", "nestedmf2a05": "ours nested, 2x mesh,\n24 steps (4 GPUs)", "gadget_zoom": "Gadget-4 zoom\n(80 cores)", "ramses_zoom": "RAMSES zoom\n(40 cores)",
       "gadget_zoompm": "Gadget-4 PM-only\n(80 cores)"}
for key, v in C.items():
    rows.append((lab.get(key, key), v.get("forward_s", v.get("wall_s")), v.get("gradient_s")))
rows.sort(key=lambda r_: r_[1])
y = onp.arange(len(rows))
ax[2].barh(y + 0.18, [r_[1] for r_ in rows], height=0.34, color=[red(0.6) if "ours" in r_[0] else blue(0.5) for r_ in rows], label="forward")
ax[2].barh(y - 0.18, [r_[2] if r_[2] else onp.nan for r_ in rows], height=0.34, color="none", edgecolor=red(0.6), hatch="////", label="gradient")
for i, r_ in enumerate(rows):
    if not r_[2]:
        ax[2].text(1.2, i - 0.18, "no gradient", va="center", fontsize=7, color="0.4")
ax[2].set_xscale("log"); ax[2].set_yticks(y); ax[2].set_yticklabels([r_[0] for r_ in rows], fontsize=7.5)
ax[2].set_xlabel("wall time on this node [s]"); ax[2].legend(frameon=False, fontsize=7.5, loc="lower right")
ax[2].set_xlim(1, None)
(REPO / "code-comp").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(REPO / "code-comp" / f"zoom_suite_accuracy_cost.{ext}", dpi=220)
print("wrote code-comp/zoom_suite_accuracy_cost.png/.pdf")
