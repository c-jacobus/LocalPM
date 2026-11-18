"""Figure + table for P3M_HALO_CORRECTION_DESIGN.md sec 10.8: the Phase 0 pair correction against the record's 2x force mesh, both on
matched ICs vs Quijote (P / P_Quijote - 1 and 1 - r per k band), fid512 (dx = 1.95) and HR sim 0 (dx = 0.98).

The 2x-mesh records exist only under the `local` long-range source (convf is 1x only: the harness asserts MF == 1), so the `local`
1x twin is drawn too: it agrees with the convf baseline to < 0.1 point in P and ~1% in 1 - r at every band, which is what makes the
two families comparable. Writes figures/pp_vs_mf2_pk_r.png (figures/, data stays in results/) and prints the markdown table.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
BLK, GRY, BLU, ORG = "#1f1f1f", "#8a8982", "#2a78d6", "#eb6834"     # reference, neutral twin, pair-correction family, 2x-mesh family

PANELS = [
    ("Quijote fiducial 512$^3$, dx = 1.95 Mpc/h (one C = 512 chunk)", "fid512", [
        ("b24_g8_convf_c512_lp2", "1x mesh, convf: production baseline", BLK, "-", "o"),
        ("b24_g8_local", "1x mesh, local long range (the 2x runs' 1x twin)", GRY, ":", "x"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.6m1k6r2.0", "pair corr. eps 0.6 Mpc/h, M = 1, halo window", BLU, "-", "o"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.3m4k6r2.0", "pair corr. eps 0.3 Mpc/h, M = 4, halo window", BLU, "--", "s"),
        ("b24_g8_mf2_local", "2x mesh, 12 steps (same dynamics)", ORG, "-", "o"),
        ("b24_g8_mf2_np24_local", "2x mesh, 24 steps", ORG, "--", "s"),
        ("b24_g8_mf2_np24_a0.05_local", "2x mesh, 24 steps, start a = 0.05", ORG, ":", "^"),
    ]),
    ("Quijote HR sim 0, 1024$^3$, dx = 0.98 Mpc/h (8 chunks of C = 512)", "0", [
        ("b24_g8_convf_c512_lp2", "1x mesh, convf: production baseline", BLK, "-", "o"),
        ("b24_g8_local", "1x mesh, local long range (the 2x runs' 1x twin)", GRY, ":", "x"),
        ("b24_g8_convf_c512_lp2_ppdens3-10w3e0.3m1k6r2.0", "pair corr. eps 0.3 Mpc/h, M = 1, halo window", BLU, "-", "o"),
        ("b24_g8_mf2_local", "2x mesh, 12 steps (same dynamics)", ORG, "-", "o"),
        ("b24_g8_mf2_np24_local", "2x mesh, 24 steps", ORG, "--", "s"),
        ("b24_g8_mf2_np24_a0.05_local", "2x mesh, 24 steps, start a = 0.05", ORG, ":", "^"),
    ]),
]
K_MIN = 0.05            # the bands below are all within 0.1 point of zero on every record


def load(sim, tag):
    sh = json.load(open(R / f"quijote_hr_matched_{sim}_{tag}.json"))["shells"]
    sh = [s for s in sh if s["k_lo"] >= K_MIN - 1e-9]
    k = onp.sqrt(onp.asarray([s["k_lo"] * s["k_hi"] for s in sh]))
    lab = [f"{s['k_lo']:g}-{s['k_hi']:.3g}" for s in sh]
    return k, lab, onp.asarray([s["P_ratio_minus_1"] for s in sh]), onp.asarray([s["one_minus_r"] for s in sh])


fig, axes = plt.subplots(3, len(PANELS), figsize=(6.6 * len(PANELS), 10.4), squeeze=False, sharex="col")
for j, (title, sim, rows) in enumerate(PANELS):
    data = [(lab, c, ls, mk) + load(sim, tag) for tag, lab, c, ls, mk in rows]
    k0, bands, dp0, omr0 = data[0][4:]
    print(f"\n### {title}\n")
    print("| run | " + " | ".join(bands) + " |")
    print("|---|" + "---|" * len(bands))
    for lab, c, ls, mk, k, _, dp, omr in data:
        lw = 2.4 if c == BLK else 1.7
        kw = dict(color=c, ls=ls, marker=mk, lw=lw, ms=4.5, label=lab, mfc="white" if ls != "-" else c, mew=1.2)
        axes[0, j].plot(k, 100 * dp, **kw)
        axes[1, j].plot(k, omr, **kw)
        if c != BLK:
            axes[2, j].plot(k, omr / omr0, **kw)
        print(f"| {lab}: P/P_Q - 1 [%] | " + " | ".join(f"{100 * v:+.2f}" for v in dp) + " |")
        if c != BLK:
            print(f"| {lab}: (1 - r) / baseline | " + " | ".join(f"{v:.3f}" for v in omr / omr0) + " |")
    axes[0, j].axhline(0, color="#b5b4ad", lw=0.8)
    axes[2, j].axhline(1, color="#b5b4ad", lw=0.8)
    axes[0, j].set_title(title, fontsize=10.5)
    axes[0, j].set_ylabel("P / P$_{\\rm Quijote}$ $-$ 1  [%]")
    axes[0, j].set_ylim(-50, 3)
    axes[1, j].set_ylabel("1 $-$ r")
    axes[1, j].set_yscale("log")
    axes[1, j].set_ylim(2e-5, 2e-1)
    axes[2, j].set_ylabel("(1 $-$ r) / (1 $-$ r)$_{\\rm baseline}$")
    axes[2, j].set_ylim(0.3, 1.6)
    axes[2, j].set_xscale("log")
    axes[2, j].set_xlabel("k  [h/Mpc]   (band centres: geometric mean of the shell edges)")
    axes[2, j].set_xticks(k0)
    axes[2, j].set_xticklabels([f"{v:.2f}" for v in k0], fontsize=8)
    axes[2, j].minorticks_off()
    for ax in axes[:, j]:
        ax.grid(True, which="major", color="#e6e5df", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, j].legend(fontsize=8, frameon=False, loc="lower left")
fig.suptitle("Pair correction in collapsed regions (Phase 0 prototype) against the 2x force mesh, matched ICs vs Quijote, z = 0 (2026-10-30)",
             fontsize=10.5)
fig.tight_layout()
out = REPO / "figures" / "pp_vs_mf2_pk_r.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=140)
print("\nwrote", out)
