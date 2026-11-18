"""Figure + table for P3M_HALO_CORRECTION_DESIGN.md sec 10.13: BullFrog step spacing on the fiducial 512^3 (dx 1.95) -- steps needed to
reach z = 0.5 and z = 1 (uniform in D from a = 0.1, the harness's QH_ZEND against the Quijote z = 0.5 / 1 truths), and schedule shapes
(CH_SCHED=lc:k1:k2:a_c, two uniform-in-D segments) against the uniform schedule at the same step count. Reads
results/quijote_hr_matched_fid512_*.json, writes figures/pp_sched.png and prints the band table.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
BLK, BLU, ORG, GRN, PUR = "#1f1f1f", "#2a78d6", "#eb6834", "#008300", "#6250d6"
BASE = "fid512_b24_g8{np}_convf_c512_lp2{z}{sched}"


def tag(np_=12, z=None, sched=None):
    return BASE.format(np="" if np_ == 12 else f"_np{np_}", z="" if z is None else f"_z{z:g}", sched="" if sched is None else "_sched" + sched.replace(":", "-"))


def load(t):
    p = R / f"quijote_hr_matched_{t}.json"
    if not p.exists():
        return None
    sh = [s for s in json.load(open(p))["shells"] if s["k_lo"] >= 0.05 - 1e-9]
    return (onp.sqrt([s["k_lo"] * s["k_hi"] for s in sh]), onp.asarray([s["P_ratio_minus_1"] for s in sh]), onp.asarray([s["one_minus_r"] for s in sh]),
            json.load(open(p))["run"].get("t_dynamics"))


PANELS = [  # (title, [(label, tag, colour, ls, marker)])
    ("steps to reach z = 0.5 (a = 0.667) and z = 1 (a = 0.5), uniform in D from a = 0.1", [
        ("z = 0, 12 steps (production)", tag(12), BLK, "-", "o"),
        ("z = 0.5, 12 steps", tag(12, 0.5), BLU, "-", "o"), ("z = 0.5, 8", tag(8, 0.5), BLU, "--", "s"),
        ("z = 0.5, 6", tag(6, 0.5), BLU, "-.", "^"), ("z = 0.5, 4", tag(4, 0.5), BLU, ":", "v"),
        ("z = 1, 8 steps", tag(8, 1.0), ORG, "--", "s"), ("z = 1, 6", tag(6, 1.0), ORG, "-.", "^"), ("z = 1, 4", tag(4, 1.0), ORG, ":", "v"),
    ]),
    ("schedule shape at a fixed step count (lc:k1:k2:a_c = k1 steps to a_c, k2 after)", [
        ("z = 0, 12 uniform (production)", tag(12), BLK, "-", "o"),
        ("z = 0, 12: early-dense lc:8:4:0.5", tag(12, None, "lc:8:4:0.5"), PUR, "--", "s"),
        ("z = 0.5, 10 uniform", tag(10, 0.5), BLU, "-", "o"),
        ("z = 0.5, 10: coarse-then-fine lc:6:4:0.5 (lightcone shape)", tag(10, 0.5, "lc:6:4:0.5"), GRN, "--", "s"),
        ("z = 0.5, 10: lc:4:6:0.5", tag(10, 0.5, "lc:4:6:0.5"), GRN, ":", "^"),
    ]),
]
fig, ax = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
for i, (title, rows) in enumerate(PANELS):
    print(f"\n### {title}\n")
    print("| run | dynamics s | " + " | ".join(["0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-0.75", "0.75-1"]) + " |")
    print("|---|---|" + "---|" * 5)
    for lab, t, c, ls, mk in rows:
        d = load(t)
        if d is None:
            print(f"| {lab} | missing: {t} |"); continue
        k, dp, omr, tdyn = d
        kw = dict(color=c, ls=ls, marker=mk, lw=2.0 if c == BLK else 1.6, ms=4.5, mfc="white" if ls != "-" else c, mew=1.1, label=lab)
        ax[i, 0].plot(k, 100 * dp, **kw); ax[i, 1].plot(k, omr, **kw)
        sel = [j for j, kk in enumerate(k) if 0.1 <= kk ** 2 / kk <= 1.0 and kk > 0.1]
        bands = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 1.0)]
        sh = [s for s in json.load(open(R / f"quijote_hr_matched_{t}.json"))["shells"]]
        row = []
        for lo, hi in bands:
            m = [s for s in sh if abs(s["k_lo"] - lo) < 1e-6]
            row.append(f"{100 * m[0]['P_ratio_minus_1']:+.2f}% / {m[0]['one_minus_r']:.1e}" if m else "--")
        print(f"| {lab} | {tdyn:.0f} | " + " | ".join(row) + " |")
    ax[i, 0].axhline(0, color="#b5b4ad", lw=0.8); ax[i, 0].set_ylim(-50, 3); ax[i, 0].set_ylabel("P / P$_{\\rm Quijote}$(z$_{\\rm end}$) $-$ 1  [%]")
    ax[i, 1].set_yscale("log"); ax[i, 1].set_ylim(2e-5, 2e-1); ax[i, 1].set_ylabel("1 $-$ r")
    ax[i, 0].set_title(title, fontsize=10.5, loc="left")
    ax[i, 0].legend(fontsize=8, frameon=False, loc="lower left")
for a in ax.ravel():
    a.set_xscale("log"); a.grid(True, which="major", color="#e6e5df", lw=0.6); a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
for a in ax[1]:
    a.set_xlabel("k  [h/Mpc]")
fig.suptitle("BullFrog step spacing, Quijote fiducial 512$^3$ (dx 1.95), convf, each run against the Quijote truth at its own end redshift (2026-10-30)", fontsize=10.5)
fig.tight_layout()
out = REPO / "figures" / "pp_sched.png"
fig.savefig(out, dpi=140); print("\nwrote", out)
