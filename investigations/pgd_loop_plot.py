"""PGD in the BullFrog loop vs post-hoc PGD vs the 2x mesh (2026-11-05; harness QH_PGDL, fid512 z = 0 vs Quijote). Top: P / P_Q - 1;
bottom: 1 - r as a ratio to the production baseline. -> figures/pgd_loop_pk_r.png"""
import json
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]; R = REPO / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
B = "quijote_hr_matched_fid512_b24_g8_convf_c512_lp2"
S = [("", "production baseline (1x, 12 steps)", INK, "-"),
     ("_pgdlxa0.015k11", "post-hoc PGD, alpha 0.015 (flat P to k = 1)", "#eb6834", "--"),
     ("_pgdlxa0.03k6", "in loop, positions, total alpha 0.03, steps 7-12", "#2a78d6", "--"),
     ("_pgdlxva0.02k6", "in loop, positions + momentum, alpha 0.02, steps 7-12", "#2a78d6", "-"),
     ("_pgdlfa0.6k6", "in loop, band-passed force, g 0.6, steps 7-12", "#1baf7a", "-"),
     ("_mf2_np24_a0.05_local", "2x force mesh, 24 steps, a = 0.05 (17x; record)", "#eda100", ":")]
ld = lambda suf: json.load(open(R / (("quijote_hr_matched_fid512_b24_g8" if suf.startswith("_mf2") else B) + suf + ".json")))["shells"]
kp = lambda sh: (onp.array([onp.sqrt(s["k_lo"] * s["k_hi"]) for s in sh]), onp.array([s["P_ratio_minus_1"] for s in sh]), onp.array([s["one_minus_r"] for s in sh]))
kb, _, rb = kp(ld(""))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 8.0), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.06))
for suf, lab, col, ls in S:
    k, p, r = kp(ld(suf)); m = k > 0.05
    kw = dict(color=col, ls=ls, lw=2.0 if ls == "-" else 1.6, marker="o", ms=3.5)
    a1.plot(k[m], 100 * p[m], label=lab, **kw); a2.plot(k[m], (r / onp.interp(k, kb, rb))[m], **kw)
a1.axhline(0, color=INK2, lw=0.8); a1.axhspan(-1, 1, color=GRID, alpha=0.6, lw=0, zorder=0)
a1.set_ylabel("P / P$_{\\rm Quijote}$ - 1  [%]"); a1.set_ylim(-26, 6)
a2.axhline(1, color=INK2, lw=0.8); a2.set_ylabel("(1 - r) / (1 - r)$_{\\rm baseline}$"); a2.set_ylim(0.75, 1.6)
a2.set_xscale("log"); a2.set_xlim(0.08, 1.6); a2.set_xlabel("k  [h/Mpc]")
for a in (a1, a2):
    a.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.legend(fontsize=8, loc="lower left", frameon=False)
a1.set_title("PGD inside the BullFrog loop: Quijote fiducial 512$^3$, z = 0, one C = 512 chunk", fontsize=10, loc="left")
out = REPO / "figures" / "pgd_loop_pk_r.png"; fig.savefig(out, dpi=160, bbox_inches="tight"); print("wrote", out)
