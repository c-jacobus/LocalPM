"""Ours at the 1x and 2x force mesh vs pmwd, matched IC (Quijote fiducial #0, 1 Gpc/h, 512^3 particles, z = 0): P / P_Quijote - 1,
1 - r(k), and the time per Gpc^3 of forward and gradient (2026-11-04, user: "show ours at 1x and 2x mesh vs pmwd, include timing").
Data: results/bench_codes_matched_ic.json (shells + timings of each run; CODE_AUDIT_2026-11-02.md and its 2026-11-04 addendum).
pmwd's 2x runs enter the timing panel only: their fields are invalid in this harness (+10..+23% power, 1 - r ~ 0.1-1; documented).
Timing panel = the N-BODY ALONE (2026-11-04, user: "time at just the N-body, for fair comparison"): results/bench_lc_nbody_only_*.json.
    python plot_ours_vs_pmwd.py   -> figures/ours_vs_pmwd_pk_r_time.{png,pdf}"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.plotting import style as ST  # noqa: E402

runs = json.load(open(REPO / "results" / "bench_codes_matched_ic.json"))["runs"]
BLUE, ORANGE = ST.SERIES[0], ST.SERIES[1]
# tag, label, colour, line style, N-body-only timing record (ours: bench_lc_nbody_only.py; pmwd: its own LPT + N-body / VJP)
NB = lambda t: json.load(open(REPO / "results" / f"bench_lc_nbody_only_{t}.json"))
SPEC = [("ours_prod_convf_c512", "ours 1x, 12 steps", BLUE, ":", NB("c256_convf_mf1")),
        ("ours_pyr_mf2_np12_c512", "ours 2x pyramid, 12 steps", BLUE, "--", NB("c256_pyr_mf2_np12")),
        ("ours_pyr_mf2_np24", "ours 2x pyramid, 24 steps", BLUE, "-", NB("c256_pyr_mf2_np24")),
        ("pmwd_m1_n16_nojit", "pmwd 1x, 16 steps", ORANGE, ":", None),
        ("pmwd_m1_n63", "pmwd 1x, 63 steps", ORANGE, "--", None),
        ("pmwd_m2_n24_nojit", "pmwd 2x, 24 steps (field invalid)", ORANGE, "-", None)]


def timing(tag, nb):
    """(forward, gradient, memory note) per Gpc^3 on one A100-80GB, N-body only."""
    if nb is not None:
        return nb["per_gpc3_forward"], nb["per_gpc3_gradient"], f"{nb['gpu_peak_gib_process']:.1f} GiB / chunk"
    r = runs[tag]
    return r["t_forward"], r["t_grad"], ("76.5 GB" if tag.startswith("pmwd_m2") else "n/m")


ST.use_prd_style(0.85)
fig = plt.figure(figsize=(12.4, 6.2))
gs = fig.add_gridspec(2, 2, width_ratios=(1.25, 1.0), height_ratios=(1.1, 1.0), hspace=0.07, wspace=0.42)
a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
for tag, lab, col, ls, _nb in SPEC:
    if tag.startswith("pmwd_m2"):
        continue
    sh = onp.asarray(runs[tag]["shells"])
    k, p1, omr = sh[:, 0], sh[:, 1], onp.maximum(sh[:, 2], 1e-9)
    lw = 2.2 if ls == "-" else 1.6
    a1.plot(k, 100 * p1, color=col, ls=ls, lw=lw, label=lab)
    a2.plot(k, omr, color=col, ls=ls, lw=lw)
a1.axhline(0, color=ST.MUTED, lw=0.8)
a1.axhspan(-1, 1, color=ST.tint(ST.MUTED, 0.12), lw=0, zorder=0)
a1.set_ylim(-30, 3); a1.set_ylabel(r"$P/P_\mathrm{Quijote} - 1\ [\%]$")
a2.set_yscale("log"); a2.set_ylim(1e-6, 2e-1); a2.set_ylabel(r"$1 - r(k)$")
for a in (a1, a2):
    a.set_xscale("log"); a.set_xlim(0.01, 1.6)
a1.tick_params(labelbottom=False)
a2.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
a1.legend(loc="lower left", fontsize=8.5)
a1.set_title(r"Quijote fid. #0, 1 Gpc$/h$, $512^3$ particles, $z = 0$, matched IC", fontsize=11)

# timing: GPU-seconds per Gpc^3, forward (solid) and gradient (light), one A100-80GB
y = onp.arange(len(SPEC))[::-1]
for yi, (tag, lab, col, ls, nb) in zip(y, SPEC):
    tf, tg, mem = timing(tag, nb)
    a3.barh(yi + 0.18, tf, height=0.34, color=col, edgecolor="white", linewidth=1.0)
    a3.barh(yi - 0.18, tg, height=0.34, color=ST.tint(col, 0.45), edgecolor="white", linewidth=1.0)
    a3.text(tf + 1.0, yi + 0.18, f"{tf:.1f} s", va="center", fontsize=8.5, color=ST.INK)
    a3.text(tg + 1.0, yi - 0.18, f"{tg:.1f} s   peak {mem}", va="center", fontsize=8.5, color=ST.MUTED)
a3.set_yticks(y)
a3.set_yticklabels([s[1].replace(" (", "\n(") for s in SPEC], fontsize=8.5)
a3.set_xlim(0, 165)
a3.set_xlabel(r"A100 seconds per Gpc$^3$ (N-body, warm)")
a3.set_title("N-body forward (dark) and gradient (light)", fontsize=11)
a3.tick_params(axis="y", length=0)
fig.text(0.125, -0.125, "Timing = N-body only, one A100-80GB, warm. ours: 2LPT start + B_k precompute + BullFrog steps + lightcone crossing on 8 open C = 256 + 32\n"
         "chunks per Gpc$^3$ (buffer + ghosts: each chunk evolves 1.95x its core's particles); gradient = forward + the reversible adjoint (back_lc) + the\n"
         "precompute / 2LPT VJPs; IC synthesis and HEFT painting excluded. pmwd: LPT + N-body, periodic box; gradient = its VJP (incl. a forward); 2x on the\n"
         "platform allocator (its gradient OOMs on the BFC pool, where its forward takes 6.8 s), peak = nvidia-smi. Fields: ours 1x and 2x/12 from one C = 512\n"
         "chunk, 2x/24 from C = 256 chunks (harness). n/m = not measured.", fontsize=7.5, color=ST.MUTED, va="bottom")
(REPO / "figures").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(REPO / "figures" / f"ours_vs_pmwd_pk_r_time.{ext}", dpi=170, bbox_inches="tight")
print("wrote figures/ours_vs_pmwd_pk_r_time.{png,pdf}")
