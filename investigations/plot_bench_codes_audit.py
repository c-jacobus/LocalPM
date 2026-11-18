"""Code audit figure (2026-11-02): P/P_Quijote - 1 and 1 - r(k) of every code at the SAME matched IC (Quijote fiducial #0, 1 Gpc/h,
512^3, z = 0), from results/bench_codes_matched_ic.json. Colour = code (categorical slots of the validated palette, fixed order),
line style = configuration; direct labels at the right edge. -> figures/bench_codes_audit_pk_r.png
    cd investigations && python plot_bench_codes_audit.py
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# categorical slots 1-7 of the validated palette (dataviz references/palette.md), one per code, fixed order
CODE = {"ours": ("HYP-PM (ours, production)", "#2a78d6"), "pmwd": ("pmwd", "#eb6834"), "fastpm": ("FastPM", "#1baf7a"),
        "cola": ("COLA (FastPM force_mode cola)", "#eda100"), "map2map": ("map2map zdep", "#e87ba4"),
        "lnca": ("LNCA (KALEIDO)", "#6250d6"), "jaxpm": ("JaxPM", "#008300")}
SERIES = [  # tag, code, line style, config label
    ("ours_prod_convf_c512", "ours", "-", "2LPT z=9, 12 BullFrog steps, 1x, convf"),
    ("pmwd_m1_n16_nojit", "pmwd", "-", "16 steps, 1x"),
    ("pmwd_m1_n63", "pmwd", "--", "63 steps, 1x"),
    ("fastpm_b1_n16", "fastpm", "-", "16 steps, 1x"),
    ("fastpm_b2_n10", "fastpm", "--", "10 steps, 2x"),
    ("fastpm_cola_b1_n16_lcdm", "cola", "-", "16 steps, 1x (growth LCDM)"),
    ("fastpm_cola_b2_n10_lcdm", "cola", "--", "10 steps, 2x (growth LCDM)"),
    ("map2map_zdep", "map2map", "-", "emulator, ZA input"),
    ("lnca_apex_20260806", "lnca", "-", "emulator, 32 substeps, apex 08-06"),
    ("lnca_apex_20260804", "lnca", "--", "apex 08-04"),
    ("jaxpm_n64", "jaxpm", "--", "64 leapfrog steps, 1x"),
]


def main():
    rec = json.load(open(REPO / "results" / "bench_codes_matched_ic.json"))
    runs = rec["runs"]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.0, 8.6), sharex=True, gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.06))
    labels = []
    for tag, code, ls, lab in SERIES:
        if tag not in runs:
            print("missing", tag)
            continue
        sh = onp.asarray(runs[tag]["shells"])
        k, p1, omr = sh[:, 0], sh[:, 1], onp.maximum(sh[:, 2], 1e-9)
        name, col = CODE[code]
        m = runs[tag]
        t = m.get("t_forward")
        hw = "CPU node" if code in ("fastpm", "cola") else "A100"
        kw = dict(color=col, ls=ls, lw=2.0 if ls == "-" else 1.5, solid_capstyle="round")
        a1.plot(k, 100 * p1, label=f"{name}: {lab} ({t:.1f} s, {hw})", **kw)
        a2.plot(k, omr, **kw)
        if ls == "-":                                      # direct label on the curve near k = 0.4
            i = int(onp.argmin(abs(k - 0.42)))
            labels.append((k[i], 100 * p1[i], name.split(" (")[0], col))
    a1.axhline(0, color=INK2, lw=0.8); a1.axhspan(-1, 1, color=GRID, alpha=0.6, lw=0, zorder=0)
    a1.set_ylabel("P / P$_{\\rm Quijote}$ - 1  [%]"); a1.set_ylim(-32, 4)
    a2.set_ylabel("1 - r(k)"); a2.set_yscale("log"); a2.set_ylim(1e-6, 2e-1)
    a2.set_xlabel("k  [h/Mpc]"); a2.set_xscale("log"); a2.set_xlim(0.0065, 1.65)
    for a in (a1, a2):
        a.grid(True, color=GRID, lw=0.6); a.tick_params(length=3)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    # direct labels beside the curves at k ~ 0.42, de-collided vertically, with a surface halo
    import matplotlib.patheffects as pe
    labels.sort(key=lambda t: t[1])
    y_prev = -1e9
    for kx, y, name, col in labels:
        y = min(max(y, -30.5), 2.5)
        y = max(y, y_prev + 2.0)
        a1.text(kx * 1.06, y, name, color=col, fontsize=8.5, va="center", ha="left",
                path_effects=[pe.withStroke(linewidth=3, foreground=SURF)])
        y_prev = y
    a1.legend(fontsize=7.6, loc="lower left", frameon=False, ncol=1)
    a1.set_title("Matched IC (Quijote fiducial #0, 1 Gpc/h, 512$^3$, z = 0): every code vs the Gadget truth, whole box", fontsize=10.5, loc="left")
    out = REPO / "figures" / "bench_codes_audit_pk_r.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
