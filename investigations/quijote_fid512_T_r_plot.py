"""T(k) = sqrt(P_ours / P_Quijote) and r(k) vs the Quijote fiducial 512^3 z = 0 snapshot, one 1 Gpc/h chunk (C = 512 + 24, 8-cell
ghosts, open BCs, 1x mesh, 12 steps from a = 0.1): production vs the convolution-shaped force (2026-10-23).
    QH_RES=512 python quijote_fid512_T_r_plot.py   -> results/quijote_fid512_T_r_c512.png
"""
import os, sys
os.environ.setdefault("QH_RES", "512")
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quijote_hr_matched_plot as QP
REPO = Path(__file__).resolve().parents[1]
SIM = os.environ.get("TR_SIM", "fid512")
_t = os.environ.get("TR_TIMES", "2.90 s per chunk,3.50 s per chunk").split(",")
RUNS = [("b24_g8_c512", "production: 2LPT long range, all-fine short range", "#2a78d6", "-", _t[0]),
        ("b24_g8_convf_c512", "new default: evolved long range by conv., multilevel short range", "#eb6834", "-", _t[1])]
INK, INK2, GRID, SURF = QP.INK, QP.INK2, QP.GRID, QP.SURF
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 7.2), sharex=True, facecolor=SURF)
for ax in (a1, a2):
    ax.set_facecolor(SURF); ax.grid(True, color=GRID, lw=1); ax.tick_params(length=0)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for tag, lab, col, ls, t in RUNS:
    d = QP.shells(SIM, tag)
    k = onp.asarray(d["k"]); T = onp.sqrt(1 + onp.asarray(d["P_ratio_minus_1"])); r = 1 - onp.asarray(d["one_minus_r"])
    m = onp.asarray(d["n_modes"]) >= 100
    a1.plot(k[m], T[m], color=col, lw=2, ls=ls, label=f"{lab} ({t})")
    a2.plot(k[m], r[m], color=col, lw=2, ls=ls, label=lab)
    for kk in (0.1, 0.2, 0.3, 0.5):
        i = onp.argmin(abs(k - kk)); print(f"{tag}: k {k[i]:.3f} T {T[i]:.4f} r {r[i]:.5f}")
a1.axhline(1.0, color=INK2, lw=1); a1.axhline(0.995, color=INK2, lw=1, ls=":"); a1.text(0.0065, 0.9955, "T = 0.995 (1% in P)", color=INK2, fontsize=8.5)
a1.set_ylim(0.9, 1.005); a1.set_ylabel(r"$T(k)=\sqrt{P_{\rm ours}/P_{\rm Quijote}}$"); a1.set_xscale("log")
a1.set_title(os.environ.get("TR_TITLE", "1 Gpc/h chunk on one A100-40GB vs Quijote fiducial (512$^3$, z = 0), matched ICs"), loc="left", fontsize=10.5)
a1.legend(frameon=False, loc="lower left", fontsize=8.5)
a2.axhline(0.999, color=INK2, lw=1, ls=":"); a2.text(0.0065, 0.9992, "r = 0.999", color=INK2, fontsize=8.5)
a2.set_ylim(0.97, 1.0005); a2.set_ylabel("r(k)"); a2.set_xlabel(r"$k$  [h/Mpc]"); a2.set_xlim(6e-3, 1.7)
for ax in (a1, a2): ax.axvline(onp.pi / QP.DX, color=GRID, lw=1)
fig.text(0.01, 0.005, os.environ.get("TR_FOOT", "C = 512 + 24, 8-cell 2LPT ghosts, open BCs, CIC, 12 BullFrog steps from a = 0.1, 1x mesh (dx = 1.95 Mpc/h);\n")
         + "times = compiled dynamics", color=INK2, fontsize=7.5, va="bottom")
fig.tight_layout(rect=(0, 0.035, 1, 1))
OUTF = os.environ.get("TR_OUT", "quijote_fid512_T_r_c512.png")
(REPO / "figures").mkdir(exist_ok=True)
fig.savefig(REPO / "figures" / OUTF, dpi=160, facecolor=SURF)
print(f"wrote figures/{OUTF}")
