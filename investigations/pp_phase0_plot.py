"""Figure for P3M_HALO_CORRECTION_DESIGN.md sec 10.5: P / P_Quijote - 1 and 1 - r per band, baseline vs the pair-correction prototypes,
fid512 (dx = 1.95) and, when the records exist, the HR sim 0 (dx = 0.98). Writes figures/pp_phase0_pk_r.png (figures/, data in results/).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
COL = ["#1f1f1f", "#2a78d6", "#eb6834", "#6250d6", "#008300"]      # near-black reference line + 4 categorical slots (validated: all checks pass)

PANELS = [
    ("fid512, dx = 1.95 (one 1 Gpc/h chunk)", "fid512", [
        ("b24_g8_convf_c512_lp2", "convf baseline"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.3m1k6r2.0", "pair corr. eps 0.3, M = 1, halo window"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.6m1k6r2.0", "eps 0.6, M = 1, halo window"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.3m4k6r2.0", "eps 0.3, M = 4 sub-steps, halo window"),
        ("b24_g8_convf_c512_lp2_ppnonew3e0.6m1k6r2.0", "eps 0.6, M = 1, all pairs"),
    ]),
    ("HR sim 0, dx = 0.98 (8 chunks of C = 512)", "0", [
        ("b24_g8_convf_c512_lp2", "convf baseline"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.3m1k6r2.0", "pair corr. eps 0.3, M = 1, halo window"),
    ]),
]


def load(sim, tag):
    p = R / f"quijote_hr_matched_{sim}_{tag}.json"
    if not p.exists():
        return None
    sh = json.load(open(p))["shells"]
    k = onp.sqrt(onp.asarray([s["k_lo"] * s["k_hi"] for s in sh]))
    return k, onp.asarray([s["P_ratio_minus_1"] for s in sh]), onp.asarray([s["one_minus_r"] for s in sh])


panels = [(t, sim, [(tag, lab, load(sim, tag)) for tag, lab in rows]) for t, sim, rows in PANELS]
panels = [(t, sim, [(tag, lab, d) for tag, lab, d in rows if d is not None]) for t, sim, rows in panels]
panels = [p for p in panels if len(p[2]) > 1]
fig, axes = plt.subplots(3, len(panels), figsize=(6.4 * len(panels), 9.6), squeeze=False, sharex="col")
for j, (title, sim, rows) in enumerate(panels):
    k0, dp0, omr0 = rows[0][2]
    for i, (tag, lab, (k, dp, omr)) in enumerate(rows):
        c = COL[i % len(COL)]
        lw = 2.4 if i == 0 else 1.8
        axes[0, j].plot(k, 100 * dp, "-o", color=c, lw=lw, ms=4, label=lab)
        if i > 0:
            axes[1, j].plot(k, 100 * (dp - dp0), "-o", color=c, lw=lw, ms=4, label=lab)
            axes[2, j].plot(k, omr / omr0, "-o", color=c, lw=lw, ms=4, label=lab)
    axes[0, j].axhline(0, color="#b5b4ad", lw=0.8); axes[1, j].axhline(0, color="#b5b4ad", lw=0.8); axes[2, j].axhline(1, color="#b5b4ad", lw=0.8)
    axes[0, j].set_title(title, fontsize=11)
    axes[0, j].set_ylabel("P / P$_{\\rm Quijote}$ $-$ 1  [%]"); axes[0, j].set_ylim(-45, 3)
    axes[1, j].set_ylabel("gain over baseline  [points of P]")
    axes[2, j].set_ylabel("(1 $-$ r) / (1 $-$ r)$_{\\rm baseline}$"); axes[2, j].set_xscale("log"); axes[2, j].set_xlabel("k  [h/Mpc]")
    axes[2, j].set_ylim(0.78, 1.04)
    for ax in axes[:, j]:
        ax.grid(True, which="major", color="#e6e5df", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, j].legend(fontsize=8.5, frameon=False, loc="lower left")
fig.suptitle("Pair correction in collapsed regions, Phase 0 prototype (2026-10-30)", fontsize=10.5)
fig.tight_layout()
out = REPO / "figures" / "pp_phase0_pk_r.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=140)
print("wrote", out, "panels:", [p[1] for p in panels])
