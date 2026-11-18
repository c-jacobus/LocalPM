"""Impact of the N-body start / step count / step SCHEDULE on P(k) and r(k) (2026-10-15).
  results/step_schedules_lightcone.png : the lightcone galaxy field of the 2 x 2 x 2 C = 256 mosaic (late 2LPT start, lptbc,
      B = 24) against the converged 24-step uniform reference (results/gate_lc_speed_equivalence_lc24vs*.json), plus the
      old production configuration against the same reference;
  results/step_schedules_snapshot.png  : the single 512^3 box at z = 0 against Quijote (results/bench_codes_matched_ic.json).
Colour = step count (categorical slots 1-4, fixed order, validated); line style = schedule (solid: uniform in D from z = 9;
dashed / dash-dot / dotted: late-dense CH_SCHED=lc:k1:k2:a_c); grey = the old production configuration.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {4: "#2a78d6", 6: "#eb6834", 8: "#1baf7a", 12: "#eda100"}
SCHED_LS = {"uniform": "-", "lc_2_4_0_75": "--", "lc_2_6_0_75": "--", "lc_1_3_0_75": "--", "lc_1_5_0_7": "-.",
            "lc_3_5_0_7": "-.", "lc_3_3_0_75": ":"}


def style(ax, ylab, log=False):
    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylab)
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def setup():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF})
    return plt.subplots(2, 1, figsize=(8.6, 7.8), sharex=True, gridspec_kw=dict(hspace=0.06))


def lightcone():
    runs = [("lc24vs12", 12, "uniform", "12 steps, uniform in D"), ("lc24vs8", 8, "uniform", "8 steps, uniform"),
            ("lc24vs6", 6, "uniform", "6 steps, uniform"),
            ("lc24vs_lc_2_6_0_75", 8, "lc_2_6_0_75", "8 steps: 2 to z = 0.33, 6 across the lightcone"),
            ("lc24vs_lc_3_5_0_7", 8, "lc_3_5_0_7", "8 steps: 3 to z = 0.43, 5 across"),
            ("lc24vs_lc_2_4_0_75", 6, "lc_2_4_0_75", "6 steps: 2 to z = 0.33, 4 across"),
            ("lc24vs_lc_1_5_0_7", 6, "lc_1_5_0_7", "6 steps: 1 to z = 0.43, 5 across"),
            ("lc24vs_lc_3_3_0_75", 6, "lc_3_3_0_75", "6 steps: 3 to z = 0.33, 3 across"),
            ("lc24vs_lc_1_3_0_75", 4, "lc_1_3_0_75", "4 steps: 1 to z = 0.33, 3 across")]
    fig, (a1, a2) = setup()
    for tag, n, sc, lab in runs:
        f = R / f"gate_lc_speed_equivalence_{tag}.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        sh = d["g"]["shells"]
        k = onp.asarray([onp.sqrt(max(r["k_lo"], 1e-3) * r["k_hi"]) for r in sh])
        p1 = onp.asarray([r["P_ratio_minus_1"] for r in sh]); omr = onp.maximum([r["one_minus_r"] for r in sh], 1e-10)
        t = f" -- fwd {d['t_fwd_new']:.1f} s, grad {d['t_grad_new']:.1f} s"
        kw = dict(color=COL[n], ls=SCHED_LS[sc], lw=2.0 if sc == "uniform" else 1.7)
        a1.plot(k, 100 * p1, label=lab + t, **kw); a2.plot(k, omr, **kw)
    f = R / "gate_lc_speed_equivalence_lc24vsold.json"
    if f.exists():
        d = json.load(open(f)); sh = d["g"]["shells"]
        k = onp.asarray([onp.sqrt(max(r["k_lo"], 1e-3) * r["k_hi"]) for r in sh])
        a1.plot(k, [100 * r["P_ratio_minus_1"] for r in sh], color=INK2, ls=(0, (5, 2, 1, 2)), lw=1.6,
                label=f"old production: z = 99, 16 steps, global LR, B = 32 -- fwd {d['t_fwd_new']:.1f} s, grad {d['t_grad_new']:.1f} s")
        a2.plot(k, onp.maximum([r["one_minus_r"] for r in sh], 1e-10), color=INK2, ls=(0, (5, 2, 1, 2)), lw=1.6)
    a1.axhline(0, color=INK2, lw=0.8)
    style(a1, r"$P_g/P_{g,\rm ref} - 1$  [%]"); style(a2, r"$1 - r_g(k)$", log=True)
    a2.set_xlabel(r"$k$  [$h$ Mpc$^{-1}$]")
    a1.set_title("Lightcone galaxy field vs the converged 24-step run (2LPT at z = 9; 2x2x2 mosaic of C = 256, 1 Gpc/h)",
                 loc="left", color=INK, fontsize=10)
    a1.legend(fontsize=7.2, frameon=False, loc="lower left")
    a2.set_ylim(1e-9, 1)
    fig.savefig(R / "step_schedules_lightcone.png", dpi=150, bbox_inches="tight")
    print("wrote", R / "step_schedules_lightcone.png")


def snapshot():
    runs = json.load(open(R / "bench_codes_matched_ic.json"))["runs"]
    sel = [("ours_cic_n16", None, "old production: ZA at z = 127, 16 steps"),
           ("ours_cic_a0.1_n12_2lpt", 12, "2LPT at z = 9, 12 steps, uniform"),
           ("ours_cic_a0.1_n8_2lpt", 8, "z = 9, 8 steps, uniform"), ("ours_cic_a0.1_n6_2lpt", 6, "z = 9, 6 steps, uniform"),
           ("ours_cic_a0.1_n4_2lpt", 4, "z = 9, 4 steps, uniform"),
           ("ours_cic_a0.1_n8_2lpt_lc_2_6_0_75", 8, "z = 9, 8 steps, late-dense lc:2:6:0.75"),
           ("ours_cic_a0.1_n6_2lpt_lc_2_4_0_75", 6, "z = 9, 6 steps, late-dense lc:2:4:0.75"),
           ("ours_cic_a0.1_n6_2lpt_lc_1_5_0_7", 6, "z = 9, 6 steps, late-dense lc:1:5:0.7"),
           ("ours_cic_a0.1_n4_2lpt_lc_1_3_0_75", 4, "z = 9, 4 steps, late-dense lc:1:3:0.75")]
    fig, (a1, a2) = setup()
    for tag, n, lab in sel:
        if tag not in runs:
            continue
        sh = onp.asarray(runs[tag]["shells"])
        if n is None:
            kw = dict(color=INK2, ls=(0, (5, 2, 1, 2)), lw=1.6)
        else:
            sc = "uniform" if "_lc_" not in tag else tag.split("_2lpt_")[1]
            kw = dict(color=COL[n], ls=SCHED_LS.get(sc, "--"), lw=2.0 if sc == "uniform" else 1.7)
        a1.plot(sh[:, 0], 100 * sh[:, 1], label=f"{lab} ({runs[tag]['t_forward']:.1f} s fwd)", **kw)
        a2.plot(sh[:, 0], onp.maximum(sh[:, 2], 1e-10), **kw)
    a1.axhline(0, color=INK2, lw=0.8)
    style(a1, r"$P/P_{\rm Quijote} - 1$  [%]"); style(a2, r"$1 - r(k)$", log=True)
    a2.set_xlabel(r"$k$  [$h$ Mpc$^{-1}$]")
    a1.set_title("Snapshot z = 0 vs Quijote (matched ICs, 512$^3$, 1 Gpc/h): N-body start, steps and schedule", loc="left",
                 color=INK, fontsize=10)
    a1.legend(fontsize=7.4, frameon=False, loc="lower left")
    a1.set_ylim(-60, 5); a2.set_ylim(1e-6, 1)
    fig.savefig(R / "step_schedules_snapshot.png", dpi=150, bbox_inches="tight")
    print("wrote", R / "step_schedules_snapshot.png")


if __name__ == "__main__":
    lightcone()
    snapshot()
