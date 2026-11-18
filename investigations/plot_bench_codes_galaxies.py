"""The code audit in matter AND HEFT galaxies (results/bench_codes_galaxies.json, bench_codes_galaxies.py): Quijote fiducial #0, 1 Gpc/h,
512^3, z = 0, real space. Rows: matter (P / P_Q, 1 - r), galaxies of the satellite-rich HOD, of the central-dominated HOD
(P_HEFT / (P_HOD - P_shot), 1 - r_g). Colours / line styles of plot_bench_codes_audit.py (code = colour, configuration = style).
    python plot_bench_codes_galaxies.py -> figures/bench_codes_galaxies_pk_r.{png,pdf}
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

REPO = Path(__file__).resolve().parents[1]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CODE = {"oracle": ("Quijote oracle", "#0b0b0b"), "ours": ("HYP-PM (ours)", "#2a78d6"), "pmwd": ("pmwd", "#eb6834"), "fastpm": ("FastPM", "#1baf7a"),
        "cola": ("COLA", "#eda100"), "map2map": ("map2map", "#e87ba4"), "lnca": ("LNCA", "#6250d6"), "jaxpm": ("JaxPM", "#008300")}
SERIES = [("quijote_oracle", "oracle", "-", "Gadget's own particles (ceiling)"),
          ("ours_prod_convf_c512", "ours", "-", "production: 12 steps, 1x, convf"),
          ("pmwd_m1_n16_nojit", "pmwd", "-", "16 steps, 1x"), ("pmwd_m1_n63", "pmwd", "--", "63 steps, 1x"),
          ("fastpm_b1_n16", "fastpm", "-", "16 steps, 1x"), ("fastpm_b2_n10", "fastpm", "--", "10 steps, 2x"),
          ("fastpm_cola_b1_n16_lcdm", "cola", "-", "16 steps, 1x"), ("fastpm_cola_b2_n10_lcdm", "cola", "--", "10 steps, 2x"),
          ("map2map_zdep", "map2map", "-", "emulator"), ("lnca_apex_20260806", "lnca", "-", "emulator, 32 substeps"),
          ("jaxpm_n64", "jaxpm", "--", "64 steps, 1x")]
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
rec = json.load(open(REPO / "results" / f"bench_codes_galaxies{TAG}.json"))
e = onp.array(rec["edges"]); k = onp.sqrt(e[:-1] * e[1:])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, ax = plt.subplots(3, 2, figsize=(10.0, 11.0), sharex=True, gridspec_kw=dict(hspace=0.07, wspace=0.22))
ends = []
for tag, code, ls, lab in SERIES:
    r = rec["runs"].get(tag)
    if r is None:
        print("missing", tag); continue
    name, col = CODE[code]
    kw = dict(color=col, ls=ls, lw=2.0 if ls == "-" else 1.5)
    for row, key, kmax in ((0, "dm", 1.5), (1, "sat", 0.8), (2, "bgs", 0.8)):
        m = (k > 0.008) & (k < kmax)
        P = onp.array(r[key]["P_ratio"]); omr = onp.maximum(onp.array(r[key]["one_minus_r"]), 1e-7)
        ax[row, 0].plot(k[m], (100 * (P[m] - 1)) if row == 0 else P[m], label=f"{name}: {lab}" if row == 0 else None, **kw)
        ax[row, 1].plot(k[m], omr[m], **kw)
    if ls == "-":
        ends.append((name, col))
ax[0, 0].axhline(0, color=INK2, lw=0.8); ax[0, 0].axhspan(-1, 1, color=GRID, alpha=0.6, lw=0, zorder=0)
ax[0, 0].set_ylabel("matter: P / P$_{\\rm Quijote}$ - 1  [%]"); ax[0, 0].set_ylim(-45, 6)
ax[0, 1].set_ylim(1e-6, 0.3)
ax[0, 1].set_ylabel("matter: 1 - r(k)"); ax[0, 1].set_yscale("log")
info = rec["hod"]
for row, kk, nm in ((1, "sat", "satellite-rich HOD"), (2, "bgs", "central-dominated HOD")):
    h = info[kk]
    ax[row, 0].axhline(1, color=INK2, lw=0.8, ls=":")
    ax[row, 0].set_ylabel("galaxies: P$_{\\rm HEFT}$ / (P$_{\\rm HOD}$ - P$_{\\rm shot}$)")
    ax[row, 1].set_ylabel("galaxies: 1 - r$_{\\rm g}$(k)"); ax[row, 1].set_yscale("log")
    for a in ax[row]:
        a.axvline(rec["K_FIT"], color=INK2, lw=0.8, ls=":")
    ax[row, 0].text(0.03, 0.95, f"{nm}: n = {rec['nbar']:.0e}, log M$_{{\\min}}$ {h['log_Mmin']:.2f}, f$_{{\\rm sat}}$ {h['f_sat']:.2f}",
                    transform=ax[row, 0].transAxes, va="top", fontsize=9.5, color=INK,
                    path_effects=[pe.withStroke(linewidth=3, foreground=SURF)])
for a in ax.ravel():
    a.set_xscale("log"); a.set_xlim(0.008, 1.6); a.grid(True, color=GRID, lw=0.6); a.tick_params(length=3)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
for a in ax[-1]:
    a.set_xlabel("k  [h/Mpc]")
ax[0, 0].legend(fontsize=7.8, loc="lower left", frameon=False)
fig.suptitle("Matched IC (Quijote fiducial #0, 1 Gpc/h, 512$^3$, z = 0, real space): matter and HEFT galaxies of every forward vs Quijote; "
             "HEFT fit in-box at k $\\leq$ 0.4", fontsize=10.5, x=0.01, ha="left", y=0.995)
for ext in ("png", "pdf"):
    out = REPO / "figures" / f"bench_codes_galaxies{TAG}_pk_r.{ext}"
    fig.savefig(out, dpi=160 if ext == "png" else None, bbox_inches="tight"); print("->", out)
# table
sh = {f"{a:g}-{b:g}": i for i, (a, b) in enumerate(zip(e[:-1], e[1:]))}
print(f"{'tag':26s} DM P 0.3-0.4 / 1-r | sat band, r_g 0.3-0.4 / 0.4-0.5 | bgs band, r_g 0.3-0.4 / 0.4-0.5")
for tag, *_ in SERIES:
    r = rec["runs"].get(tag)
    if r is None:
        continue
    i, j = sh["0.3-0.4"], sh["0.4-0.5"]
    print(f"{tag:26s} {100 * (r['dm']['P_ratio'][i] - 1):+6.1f}% {r['dm']['one_minus_r'][i]:.1e} | "
          + " | ".join(f"{r[kk]['band']:.3f}, {1 - r[kk]['one_minus_r'][i]:.3f} / {1 - r[kk]['one_minus_r'][j]:.3f}" for kk in ("sat", "bgs")))
