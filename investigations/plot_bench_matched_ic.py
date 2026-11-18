"""P(k)/P_truth - 1 and 1 - r(k) of every code against Quijote (1 Gpc/h, z = 0) and AbacusSummit c000 (2 Gpc/h, z = 0.2), from
bench_codes_matched_ic.py compare (results/bench_codes_matched_ic{,_abacus}.json). Colour = code (categorical slots 1-4,
validated: adjacent CVD dE >= 9.1; the two below-3:1 hues are relieved by direct labels), line style = configuration.
Abacus: the truth is a 3% particle subsample -- the grey curves are its shot-noise floor: the P offset it induces and
the 1 - r ceiling no code can beat.
    python plot_bench_matched_ic.py -> results/bench_matched_ic_pk_r_{quijote,abacus}.png
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CODE = {"ours": ("HYP-PM (ours)", "#2a78d6"), "pmwd": ("pmwd", "#eb6834"), "jaxpm": ("JaxPM", "#eb6834"),
        "fastpm": ("FastPM", "#eda100")}
# tag -> (code, line style, short config label); a missing tag is skipped
SERIES = [                                                   # user, 2026-10-15: compare against JaxPM only
    ("ours_cic_a0.1_n6_2lpt", "ours", "-", "2LPT at z = 9, 6 steps (new)"),
    ("ours_cic_n16", "ours", "--", "ZA at z = 127, 16 steps (old)"),
    ("jaxpm_n16", "jaxpm", "-", "16 steps"),
    ("jaxpm_n64", "jaxpm", "--", "64 steps"),
]


def hw(code, m):
    t = m.get("t_forward")
    hard = "1 GPU" if code != "fastpm" else "1 CPU node"
    return f"{t:.1f} s fwd, {hard}" if t is not None else hard


def plot(dataset):
    f = REPO / "results" / ("bench_codes_matched_ic.json" if dataset == "quijote" else f"bench_codes_matched_ic_{dataset}.json")
    if not f.exists():
        print("missing", f)
        return
    rec = json.load(open(f))
    runs = rec["runs"]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 8.0), sharex=True, gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.06))
    ends = {}
    for tag, code, ls, lab in SERIES:
        if tag not in runs:
            continue
        sh = onp.asarray(runs[tag]["shells"])
        k, p1, omr = sh[:, 0], sh[:, 1], onp.maximum(sh[:, 2], 1e-9)
        name, col = CODE[code]
        kw = dict(color=col, ls=ls, lw=2.0 if ls == "-" else 1.6, solid_capstyle="round")
        a1.plot(k, 100 * p1, label=f"{name}: {lab} ({hw(code, runs[tag])})", **kw)
        a2.plot(k, omr, **kw)
        if ls == "-":
            ends[code] = (k[-1], 100 * p1[-1])
    if dataset == "abacus" and "P_shot" in rec:                 # the subsample's shot-noise floor
        kt, Pt = onp.asarray(rec["truth_shells"]).T
        frac = rec["P_shot"] / Pt
        a1.plot(kt, -100 * frac, color=INK2, lw=1.2, ls="-.", label="truth shot noise: P_shot / P_truth (offset of a perfect code)")
        a2.plot(kt, 1 - onp.sqrt(onp.clip(1 - frac, 1e-9, 1)), color=INK2, lw=1.2, ls="-.", label="_nolegend_")
        a2.text(kt[-1], 1 - onp.sqrt(max(1 - frac[-1], 1e-9)), " shot-noise\n ceiling", color=INK2, va="center", fontsize=8.5)
    placed = []                                                # direct labels (relief for the low-contrast hues), de-collided
    for code, (x, y) in sorted(ends.items(), key=lambda kv: -kv[1][1]):
        while any(abs(y - p_) < 4.0 for p_ in placed):
            y -= 1.0
        placed.append(y)
        a1.annotate(CODE[code][0], (x, y), xytext=(4, 0), textcoords="offset points", color=INK, fontsize=8.5, va="center")
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_ylabel(r"$P(k)/P_{\rm truth}(k) - 1$  [%]")
    a2.set_ylabel(r"$1 - r(k)$")
    a2.set_yscale("log")
    a2.set_xlabel(r"$k$  [$h$ Mpc$^{-1}$]")
    for a in (a1, a2):
        a.set_xscale("log")
        a.grid(True, which="major", color=GRID, lw=0.7)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    a1.set_ylim(-75, 15)
    a2.set_ylim(1e-6, 1.5)
    title = ("Quijote fiducial #0, 1 Gpc/h, 512$^3$, z = 0" if dataset == "quijote"
             else "AbacusSummit c000_ph000, 2 Gpc/h, 512$^3$ (dx = 3.9 Mpc/h), z = 0.2")
    a1.set_title(f"Matched ICs vs {title}", loc="left", color=INK, fontsize=11)
    a1.legend(loc="lower left", fontsize=7.6, frameon=False, ncol=1)
    out = REPO / "results" / f"bench_matched_ic_pk_r_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    for ds in ("quijote", "abacus"):
        plot(ds)
