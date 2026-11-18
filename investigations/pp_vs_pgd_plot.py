"""Figure for P3M_HALO_CORRECTION_DESIGN.md sec 11.7: P3M-in-halos vs PGD vs their combination on the same axes (fid512 z = 0 states
of our forward vs the Quijote truth). Top: P / P_Quijote - 1 per shell; bottom: 1 - r as a RATIO to the production baseline (< 1 =
better phases). Writes figures/pp_vs_pgd_pk_r.png.
    cd investigations && python pp_vs_pgd_plot.py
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
AQUA, ORG, VIO, YEL = "#1baf7a", "#eb6834", "#6250d6", "#eda100"      # P3M, PGD, P3M + PGD, 2x mesh


def harness(suf, base="quijote_hr_matched_fid512_b24_g8_convf_c512_lp2"):
    sh = json.load(open(R / f"{base}{suf}.json"))["shells"]
    return sh


def pgd(tag, key):
    return json.load(open(R / f"pp_pgd_fid512_{tag}.json"))["results"][key]["shells"]


def kp(sh):
    return onp.array([onp.sqrt(s["k_lo"] * s["k_hi"]) for s in sh]), onp.array([s["P_ratio_minus_1"] for s in sh]), onp.array([s["one_minus_r"] for s in sh])


base = harness("")
kb, pb, rb = kp(base)
SERIES = [
    (harness(""), "production baseline (1x mesh, convf, 12 steps)", INK, "-", "o"),
    (harness("_pplist_ppdens3-10w3e0.2m8k4r2.0"), "P3M: Eulerian list, eps 0.2, M = 8, steps 5-12 (35x dynamics)", AQUA, "-", "o"),
    (pgd("base_small", "kl0.35_ks1.6_a0.01"), "PGD alpha 0.01, power-matched to P3M at k 0.3-0.5 (~1 force evaluation)", ORG, "--", "s"),
    (pgd("base_small", "kl0.35_ks1.6_a0.015"), "PGD alpha 0.015, flattens P to k = 1", ORG, "-", "s"),
    (pgd("L4", "kl0.35_ks1.6_a0.005"), "P3M + PGD alpha 0.005", VIO, "--", "^"),
    (pgd("L4", "kl0.35_ks1.6_a0.01"), "P3M + PGD alpha 0.01", VIO, "-", "^"),
    (harness("_mf2_np24_a0.05_local", base="quijote_hr_matched_fid512_b24_g8"), "2x force mesh, 24 steps, a = 0.05 (17x; record)", YEL, ":", "D"),
]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.8, 8.4), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.06))
for sh, lab, col, ls, mk in SERIES:
    k, p1, omr = kp(sh)
    m = k > 0.05
    kw = dict(color=col, ls=ls, lw=2.0 if ls == "-" else 1.6, marker=mk, ms=3.8, solid_capstyle="round")
    a1.plot(k[m], 100 * p1[m], label=lab, **kw)
    # 1 - r ratio to the baseline on the same shells (the 2x record shares the band edges)
    a2.plot(k[m], (omr / onp.interp(k, kb, rb))[m], **kw)
a1.axhline(0, color=INK2, lw=0.8); a1.axhspan(-1, 1, color=GRID, alpha=0.6, lw=0, zorder=0)
a1.set_ylabel("P / P$_{\\rm Quijote}$ - 1  [%]"); a1.set_ylim(-26, 6)
a2.axhline(1, color=INK2, lw=0.8)
a2.set_ylabel("(1 - r) / (1 - r)$_{\\rm baseline}$"); a2.set_ylim(0.6, 1.6); a2.set_xscale("log"); a2.set_xlabel("k  [h/Mpc]"); a2.set_xlim(0.08, 1.6)
a2.text(0.085, 0.63, "better phases", color=INK2, fontsize=8.5, va="bottom"); a2.text(0.085, 1.55, "worse phases", color=INK2, fontsize=8.5, va="top")
for a in (a1, a2):
    a.grid(True, color=GRID, lw=0.6); a.tick_params(length=3)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.legend(fontsize=8, loc="lower left", frameon=False)
a1.set_title("P3M-in-halos vs PGD vs both: fid512 z = 0 states of the forward against Quijote (same analysis, same bands)", fontsize=10, loc="left")
out = REPO / "figures" / "pp_vs_pgd_pk_r.png"
fig.savefig(out, dpi=160, bbox_inches="tight"); print("wrote", out)
