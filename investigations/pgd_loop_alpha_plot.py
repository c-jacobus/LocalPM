"""In-loop PGD, positions + velocity (harness QH_PGDL=xv, steps 7-12), varying the total alpha: T(k) = sqrt(P / P_Quijote) and r(k) against
the Quijote fiducial z = 0 truth, one C = 512 chunk (P3M_VS_PGD_2026-11-02.md sec 5). -> figures/pgd_loop_xv_alpha_T_r.{png,pdf}"""
import json
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]; R = REPO / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
B = "quijote_hr_matched_fid512_b24_g8_convf_c512_lp2"
ALPHAS = [(0.0, ""), (0.005, "_pgdlxva0.005k6"), (0.01, "_pgdlxva0.01k6"), (0.015, "_pgdlxva0.015k6"), (0.02, "_pgdlxva0.02k6"), (0.03, "_pgdlxva0.03k6")]
COL = ["#0b0b0b", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]     # alpha 0 = the production run (ink); blue ramp light -> dark
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 7.6), sharex=True, gridspec_kw=dict(hspace=0.06))
rows = []
for (al, suf), col in zip(ALPHAS, COL):
    d = json.load(open(R / f"{B}{suf}.json")); sh = d["shells"]
    k = onp.array([onp.sqrt(s["k_lo"] * s["k_hi"]) for s in sh]); m = k > 0.008
    T = onp.sqrt(1 + onp.array([s["P_ratio_minus_1"] for s in sh])); r = 1 - onp.array([s["one_minus_r"] for s in sh])
    lab = "production (no PGD)" if al == 0 else f"$\\alpha$ = {al:g}"
    kw = dict(color=col, lw=2.0, marker="o", ms=3.5)
    a1.plot(k[m], T[m], label=lab, **kw); a2.plot(k[m], r[m], **kw)
    e = d["run"]["evolved"]; rows.append((al, T, r, e))
a1.axhline(1, color=INK2, lw=0.8); a1.axhspan(0.995, 1.005, color=GRID, alpha=0.7, lw=0, zorder=0)
a1.set_ylabel("T(k) = $\\sqrt{P / P_{\\rm Quijote}}$"); a1.set_ylim(0.76, 1.04)
a2.axhline(1, color=INK2, lw=0.8); a2.set_ylabel("r(k)"); a2.set_ylim(0.95, 1.001)
a2.set_xscale("log"); a2.set_xlim(0.04, 1.6); a2.set_xlabel("k  [h/Mpc]")
for a in (a1, a2):
    a.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.legend(fontsize=9, loc="lower left", frameon=False, title="PGD in the loop, positions + velocity, steps 7-12", title_fontsize=9)
a1.set_title("Quijote fiducial 512$^3$, z = 0, one C = 512 chunk: T(k) and r(k) vs the Gadget truth", fontsize=10, loc="left")
for ext in ("png", "pdf"):
    out = REPO / "figures" / f"pgd_loop_xv_alpha_T_r.{ext}"; fig.savefig(out, dpi=170 if ext == "png" else None, bbox_inches="tight"); print("wrote", out)
sh = json.load(open(R / f"{B}.json"))["shells"]; lab = [f"{s['k_lo']:g}-{s['k_hi']:g}" for s in sh]
idx = [lab.index(b) for b in ("0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-0.75", "0.75-1", "1-1.5")]
for al, T, r, e in rows:
    print(f"alpha {al:<6g} T " + " ".join(f"{T[i]:.3f}" for i in idx) + " | r " + " ".join(f"{r[i]:.4f}" for i in idx) + f" | skew {e['skew']:+.0f} max {e['max']:.0f}")
