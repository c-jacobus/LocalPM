"""Figure for P3M_HALO_CORRECTION_DESIGN.md sec 11 (2026-11-02): the pair correction with the fused kernels on the fid512 harness --
P / P_Quijote - 1 and 1 - r per k band for the production baseline, the Phase 0 stencil, the best stencil and list settings, the
cheap list setting, and the record's 2x-mesh runs (local long range; its 1x twin matches convf to < 0.1 pt). Writes
figures/pp_phase1_pk_r.png.
    cd investigations && python pp_phase1_plot.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLU, AQUA, ORG, VIO = "#2a78d6", "#1baf7a", "#eb6834", "#6250d6"     # stencil family, list family, 2x-mesh family, baseline-ish
SERIES = [  # (tag suffix, label, colour, ls)
    ("", "1x mesh, convf: production baseline (3.1 s dynamics)", INK, "-"),
    ("_ppdens3-10w3e0.6m1k6r2.0", "stencil w3, eps 0.6, M=1, steps 7-12 (Phase 0; 5.9 s)", BLU, ":"),
    ("_ppk_ppdens3-10w4e0.3m4k4r2.0", "stencil w4, eps 0.3, M=4, steps 5-12 (30 s)", BLU, "-"),
    ("_pplist_ppdens3-10w3e0.6m1k4r2.0", "Eulerian list, eps 0.6, M=1, steps 5-12 (17 s)", AQUA, ":"),
    ("_pplist_ppdens3-10w3e0.3m4k4r2.0", "Eulerian list, eps 0.3, M=4, steps 5-12 (54 s)", AQUA, "--"),
    ("_pplist_ppdens3-10w3e0.2m8k4r2.0", "Eulerian list, eps 0.2, M=8, steps 5-12 (108 s)", AQUA, "-"),
    ("_mf2_local", "2x force mesh, 12 steps (7x dynamics)", ORG, ":"),
    ("_mf2_np24_a0.05_local", "2x force mesh, 24 steps, start a = 0.05 (17x)", ORG, "-"),
]


def load(suf):
    base = "quijote_hr_matched_fid512_b24_g8_convf_c512_lp2" if not suf.startswith("_mf2") else "quijote_hr_matched_fid512_b24_g8"
    f = R / f"{base}{suf}.json"
    if not f.exists():
        return None
    sh = json.load(open(f))["shells"]
    k = onp.sqrt([s["k_lo"] * s["k_hi"] if s["k_lo"] > 0 else s["k_hi"] ** 2 / 4 for s in sh])
    return k, onp.array([s["P_ratio_minus_1"] for s in sh]), onp.array([s["one_minus_r"] for s in sh])


plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.8, 8.4), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.06))
for suf, lab, col, ls in SERIES:
    d = load(suf)
    if d is None:
        print("missing", suf); continue
    k, p1, omr = d
    m = k > 0.05
    kw = dict(color=col, ls=ls, lw=2.0 if ls == "-" else 1.6, marker="o", ms=3.5, solid_capstyle="round")
    a1.plot(k[m], 100 * p1[m], label=lab, **kw); a2.plot(k[m], onp.maximum(omr[m], 1e-7), **kw)
a1.axhline(0, color=INK2, lw=0.8); a1.axhspan(-1, 1, color=GRID, alpha=0.6, lw=0, zorder=0)
a1.set_ylabel("P / P$_{\\rm Quijote}$ - 1  [%]"); a1.set_ylim(-26, 2)
a2.set_ylabel("1 - r(k)"); a2.set_yscale("log"); a2.set_ylim(1e-4, 1e-1); a2.set_xscale("log"); a2.set_xlabel("k  [h/Mpc]"); a2.set_xlim(0.08, 1.6)
for a in (a1, a2):
    a.grid(True, color=GRID, lw=0.6); a.tick_params(length=3)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.legend(fontsize=8, loc="lower left", frameon=False)
a1.set_title("P3M-in-halos with the fused kernels vs the 2x mesh: Quijote fiducial 512$^3$, dx = 1.95 Mpc/h, one C = 512 chunk", fontsize=10, loc="left")
out = REPO / "figures" / "pp_phase1_pk_r.png"
fig.savefig(out, dpi=160, bbox_inches="tight"); print("wrote", out)
