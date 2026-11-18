"""REALISTIC_HALO_MODEL 7.57 e regenerated with BOTH galaxy models (user, 2026-11-03: "regenerate the P(k) and r(k) plots for DM and
galaxies using HEFT and S3 for each"): real space, AbacusSummit small c000 ph3001 at z = 0.2, the 1x forward, the 2x force mesh and
1x + PGD (k_l 0.35, k_s 1.6, alpha 0.1). Matter: abacus_pgd_matter_ph3001{,_r512}.json (tracer-independent); galaxies: HEFT from
abacus_pgd_real_gal_ph3001{,_r512}.json, S3 ladder from abacus_pgd_real_gal_s3_ph3001{,_r512}.json (abacus_s3_real_gal.py), both
with coefficients fit in-box at k <= K_FIT. Same panels and axes as abacus_pgd_test.prd_fig.
    python plot_abacus_prd_real_tracers.py   -> figures/abacus_pgd_prd_real_tracers.{png,pdf} (3 x 2),
                                                figures/abacus_pgd_prd_real_{heft,s3}.{png,pdf} (2 x 2 each)
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from hyppm.plotting import style as ST

REPO = Path(__file__).resolve().parents[1]
RES_, FIG = REPO / "results", REPO / "figures"
PH, KFIT = "3001", None
ld = lambda n: json.loads((RES_ / n).read_text())
m1, m2 = ld(f"abacus_pgd_matter_ph{PH}.json"), ld(f"abacus_pgd_matter_ph{PH}_r512.json")
GAL = {"HEFT": (ld(f"abacus_pgd_real_gal_ph{PH}.json"), ld(f"abacus_pgd_real_gal_ph{PH}_r512.json")),
       "S3": (ld(f"abacus_pgd_real_gal_s3_ph{PH}.json"), ld(f"abacus_pgd_real_gal_s3_ph{PH}_r512.json"))}
KFIT = GAL["HEFT"][0]["K_FIT"]
KEY_PGD = "kl0.35_ks1.6_a0.1"
kc = lambda e: onp.sqrt(onp.array(e)[:-1] * onp.array(e)[1:])
C1, C2, CP = ST.SERIES[0], ST.SERIES[1], ST.SERIES[2]
LABS = ["1x forward ($\\Delta x = 1.95\\,h^{-1}$Mpc)", "2x force mesh ($\\Delta x = 0.98$)", "1x forward + PGD"]


def rows_of(tr):
    g1, g2 = GAL[tr]
    return [(LABS[0], C1, m1["results"]["alpha 0"], g1["results"]["forward"]),
            (LABS[1], C2, m2["results"]["alpha 0"], g2["results"]["forward"]),
            (LABS[2], CP, m1["results"][KEY_PGD], g1["results"]["forward + PGD"])]


def matter_panels(a0, a1, rows, km):
    for lab, col, dm, _ in rows:
        a0.semilogx(km, dm["P_ratio"], "-", color=col, lw=1.6, label=lab)
        a1.loglog(km, 1 - onp.array(dm["r"]), "-", color=col, lw=1.6)
    a0.axhline(1, color=ST.MUTED, lw=0.8, ls=":")
    a0.set_ylim(0.5, 1.12); a0.set_ylabel(r"$P_{\rm m}^{\rm model} / P_{\rm m}^{\rm Abacus}$")
    a1.set_ylim(2e-4, 0.4); a1.set_ylabel(r"$1 - r_{\rm m}(k)$")


def galaxy_panels(a0, a1, rows, kg, tr):
    for lab, col, _, gal in rows:
        for t, ls in (("T_sat", "-"), ("T_bgs", "--")):
            a0.semilogx(kg, gal[t]["P_ratio"], ls, color=col, lw=1.6)
            a1.loglog(kg, 1 - onp.array(gal[t]["r"]), ls, color=col, lw=1.6)
    a0.axhline(1, color=ST.MUTED, lw=0.8, ls=":")
    for a in (a0, a1):
        a.axvline(KFIT, color=ST.MUTED, lw=0.8, ls=":")
    a0.set_ylim(0.7, 2.1)                                  # one range for both tracers (comparable rows)
    a0.set_ylabel(r"$P_{\rm g}^{\rm %s} / (P_{\rm g}^{\rm HOD} - 1/\bar n)$" % tr)
    a1.set_ylim(8e-3, 0.5); a1.set_ylabel(r"$1 - r_{\rm g}(k)$")


def finish(fig, ax, labels, name, size):
    for a in ax.ravel():
        a.set_xlim(0.09, 1.6)
    for a in ax[-1]:
        a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    for a, lab in zip(ax.ravel(), labels):
        a.text(0.03, 0.95, lab, transform=a.transAxes, ha="left", va="top", fontsize=11, color=ST.INK)
    ax[0, 0].legend(loc="lower left", fontsize=9.5, handlelength=1.8)
    ax[1, 0].legend([Line2D([], [], color=ST.INK, lw=1.4, ls="-"), Line2D([], [], color=ST.INK, lw=1.4, ls="--")],
                    ["satellite-rich HOD", "central-dominated HOD"], loc="lower left", fontsize=9.5, handlelength=1.8)
    fig.align_ylabels(ax[:, 0]); fig.align_ylabels(ax[:, 1])
    for ext in ("png", "pdf"):
        out = FIG / f"{name}.{ext}"
        fig.savefig(out, dpi=200 if ext == "png" else None)
        print("->", out)
    plt.close(fig)


ST.use_prd_style()
km, kg = kc(m1["edges"]), kc(GAL["HEFT"][0]["edges"])
# combined: matter, HEFT galaxies, S3 galaxies
fig, ax = plt.subplots(3, 2, figsize=(7.0, 8.4), sharex=True)
matter_panels(ax[0, 0], ax[0, 1], rows_of("HEFT"), km)
galaxy_panels(ax[1, 0], ax[1, 1], rows_of("HEFT"), kg, "HEFT")
galaxy_panels(ax[2, 0], ax[2, 1], rows_of("S3"), kg, "S3")
fig.subplots_adjust(left=0.1, right=0.985, bottom=0.065, top=0.99, wspace=0.3, hspace=0.08)
finish(fig, ax, ("(a) matter, real space", "(b)", "(c) galaxies, HEFT", "(d)", "(e) galaxies, S3 ladder", "(f)"),
       "abacus_pgd_prd_real_tracers", None)
# one 2 x 2 per tracer (the record's layout)
for tr in ("HEFT", "S3"):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.9), sharex=True)
    matter_panels(ax[0, 0], ax[0, 1], rows_of(tr), km)
    galaxy_panels(ax[1, 0], ax[1, 1], rows_of(tr), kg, tr)
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.095, top=0.985, wspace=0.3, hspace=0.08)
    finish(fig, ax, ("(a) matter, real space", "(b)", f"(c) galaxies, {tr}" + (" ladder" if tr == "S3" else ""), "(d)"),
           f"abacus_pgd_prd_real_{tr.lower()}", None)
# the numbers behind the figure
e = onp.array(GAL["HEFT"][0]["edges"])
sh = {f"{a:g}-{b:g}": i for i, (a, b) in enumerate(zip(e[:-1], e[1:]))}
print("shells:", list(sh))
for tr in ("HEFT", "S3"):
    for lab, _, dm, gal in rows_of(tr):
        print(f"{tr:4s} {lab[:16]:16s} band sat {gal['T_sat']['band']:.3f} bgs {gal['T_bgs']['band']:.3f} | r_g sat "
              + " / ".join(f"{gal['T_sat']['r'][sh[k]]:.3f}" for k in ("0.3-0.4", "0.4-0.5", "0.6-0.8"))
              + " | r_g bgs " + " / ".join(f"{gal['T_bgs']['r'][sh[k]]:.3f}" for k in ("0.3-0.4", "0.4-0.5", "0.6-0.8")))
