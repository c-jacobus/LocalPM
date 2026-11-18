"""P(k) ratio and r(k) of our matched-IC forward vs the Quijote latin_hypercube_HR Gadget-III z = 0 snapshots (2026-10-22), in
narrow log-spaced k shells over the whole 1024^3 box (power and cross-power summed within each shell first, CLAUDE.md), one line per
sim, with the sCOLA paper's quoted accuracy marks (1% in P to k = 0.4; r > 0.999 to k = 0.6, their 2x mesh) as reference ticks.

    python quijote_hr_matched_plot.py [sims...]   -> results/quijote_hr_matched_pk_r.png, results/quijote_hr_matched_shells.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QH_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched"))
RES, BOX = int(os.environ.get("QH_RES", 1024)), 1000.0
DX = BOX / RES
SIMS = sys.argv[1:] or ["0", "1"]
TAGS = os.environ.get("QH_TAGS", "b24_g8,b24_g8_mf2,b24_g8_np24,b24_g8_evsrc,b24_g8_local,b24_g8_mf2_local,b24_g8_mf2_np24_local").split(",")
_LS = ["-", (0, (4, 2)), (0, (6, 2, 1, 2)), (0, (1, 1.5)), (0, (3, 1, 1, 1)), (0, (5, 1, 1, 1, 1, 1)), (0, (2, 1))]
_PART = {"mf2": "2x mesh", "mf3": "3x mesh", "np24": "24 steps", "np48": "48 steps", "a0.05": "start a = 0.05",
         "evsrc": "evolved long-range source (global)", "nosplit": "no split: Dirichlet Poisson on the chunk mesh, 2LPT BCs", "conv": "conv long range (multilevel, LPT field)", "ml": "multilevel short range", "sw6": "2x mesh from step 7", "sw12": "2x mesh from step 13", "sw16": "2x mesh from step 17", "sw8": "2x mesh from step 9",
         "nv8": "8 V + 8 DC",
         "local": "local evolved source", "local0": "local solve, 2LPT source (gate)", "mf2f2": "2x mesh, split halved"}


def STYLE_of(tag):
    parts = tag.split("_")[2:]
    label = ", ".join(_PART.get(x, x) for x in parts) if parts else "1x mesh, 12 steps"
    idx = TAGS.index(tag) if tag in TAGS else len(TAGS)
    return _LS[idx % len(_LS)], label


class _Style(dict):
    def __missing__(self, k):
        return STYLE_of(k)


STYLE = _Style({"b24_g8": ("-", "1x mesh, 12 steps")})
NSH = 40
# the reference palette (dataviz skill): categorical slots 1 and 2, validated (CVD dE 10.3, normal-vision 21.1, contrast >= 3:1)
SERIES = {"0": "#2a78d6", "1": "#eb6834"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#dcdbd6", "#fcfcfb"


def shells(sim, TAG):
    cache = OUT / sim / f"shells_{TAG}_{NSH}.json"
    if cache.exists():
        return json.load(open(cache))
    dt = onp.load(OUT / sim / f"delta_true_{RES}.npy").astype(onp.float64)
    A = onp.fft.rfftn(dt); del dt
    dm = onp.load(OUT / sim / f"delta_model_{TAG}_{RES}.npy").astype(onp.float64)
    Bh = onp.fft.rfftn(dm); del dm
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
    edges = onp.geomspace(2 * onp.pi / BOX, onp.pi / DX, NSH + 1)
    Pa = onp.zeros(NSH); Pb = onp.zeros(NSH); X = onp.zeros(NSH); n = onp.zeros(NSH)
    for i in range(RES):                                   # plane by plane: no full K grid
        K = onp.sqrt(k1[i] ** 2 + k1[:, None] ** 2 + kz[None, :] ** 2)
        w = onp.full(K.shape, 2.0); w[:, 0] = 1.0; w[:, -1] = 1.0
        b = onp.clip(onp.searchsorted(edges, K, side="right") - 1, -1, NSH)
        m = (b >= 0) & (b < NSH)
        bb = b[m]
        Pa += onp.bincount(bb, weights=(w * abs(Bh[i]) ** 2)[m], minlength=NSH)
        Pb += onp.bincount(bb, weights=(w * abs(A[i]) ** 2)[m], minlength=NSH)
        X += onp.bincount(bb, weights=(w * (Bh[i] * A[i].conj()).real)[m], minlength=NSH)
        n += onp.bincount(bb, weights=w[m], minlength=NSH)
    ok = n > 0
    kc = onp.sqrt(edges[:-1] * edges[1:])
    rec = dict(k=kc[ok].tolist(), n_modes=n[ok].tolist(), P_ratio_minus_1=(Pa[ok] / Pb[ok] - 1).tolist(),
               one_minus_r=(1 - X[ok] / onp.sqrt(Pa[ok] * Pb[ok])).tolist())
    json.dump(rec, open(cache, "w"))
    return rec


def main():
    data = {}
    for s in SIMS:
        P = json.load(open(OUT / s / "prep.json"))["cosmology"]
        for T in TAGS:
            if (OUT / s / f"delta_model_{T}_{RES}.npy").exists():
                data[f"{s}:{T}"] = shells(s, T)
                data[f"{s}:{T}"]["label"] = f"sim {s} ($\\sigma_8$ {P['sigma_8']:.2f}), {STYLE[T][1]}"
                data[f"{s}:{T}"]["sim"], data[f"{s}:{T}"]["tag"] = s, T
    json.dump(data, open(REPO / "results" / f"quijote_hr_matched_shells{'' if RES == 1024 else f'_{RES}'}.json", "w"), indent=1)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.titlecolor": INK})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.4), sharex=True, facecolor=SURF)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURF)
        ax.grid(True, which="major", color=GRID, linewidth=1, linestyle="-")
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for key, d in data.items():
        k = onp.asarray(d["k"]); c = SERIES.get(d["sim"], "#2a78d6"); ls = STYLE[d["tag"]][0]
        ax1.plot(k, 100 * onp.asarray(d["P_ratio_minus_1"]), color=c, lw=2, ls=ls, solid_joinstyle="round", solid_capstyle="round", label=d["label"])
        ax2.plot(k, onp.asarray(d["one_minus_r"]), color=c, lw=2, ls=ls, solid_joinstyle="round", solid_capstyle="round", label=d["label"])
    # the paper's quoted marks (sCOLA vs Gadget4, 2x mesh, 10 steps): 1% to k = 0.4; r > 0.999 to k = 0.6
    ax1.axhline(-1.0, color=INK2, lw=1, ls=":"); ax1.axvline(0.4, color=INK2, lw=1, ls=":")
    ax1.text(0.41, -0.9, "sCOLA: 1% to k = 0.4", color=INK2, fontsize=8.5, va="bottom")
    ax2.axhline(1e-3, color=INK2, lw=1, ls=":"); ax2.axvline(0.6, color=INK2, lw=1, ls=":")
    ax2.text(0.61, 1.15e-3, "sCOLA: r > 0.999 to k = 0.6", color=INK2, fontsize=8.5, va="bottom")
    ax1.set_xscale("log"); ax1.set_ylim(-15, 1.5); ax1.set_xlim(6e-3, 3.3)
    ax1.set_ylabel(r"$P_{\rm ours}\,/\,P_{\rm Gadget} - 1$  [%]")
    ax1.set_title(f"Our forward vs Quijote {'HR' if RES == 1024 else 'fiducial'} (Gadget-III) at z = 0, matched ICs, {RES}$^3$ in 1 Gpc/h",
                  loc="left", fontsize=10.5)
    ax2.set_yscale("log"); ax2.set_ylim(5e-8, 0.2)
    ax2.set_ylabel(r"$1 - r(k)$"); ax2.set_xlabel(r"$k$  [h/Mpc]")
    ax1.legend(frameon=False, loc="lower left", fontsize=8)
    for ax in (ax1, ax2):
        ax.axvline(onp.pi / DX, color=GRID, lw=1)
    ax1.text(onp.pi / DX * 0.97, -14.5, "Nyquist", color=INK2, fontsize=8.5, ha="right")
    fig.text(0.01, 0.004, f"open tiles (C = 256 + 24, 8-cell 2LPT ghosts), 12 BullFrog steps from 2LPT at a = 0.1, CIC, split {1.8 * 4 * DX:.0f} Mpc/h;\n"
             "long range from the 2LPT density (the production design) unless noted; dynamics times in GRAVITY_SPLIT_RESULTS.md",
             color=INK2, fontsize=7.5, va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    sfx = ("" if RES == 1024 else f"_{RES}") + os.environ.get("QH_FIG", "")          # QH_FIG: an extra suffix for a variant figure
    (REPO / "figures").mkdir(exist_ok=True)
    fig.savefig(REPO / "figures" / f"quijote_hr_matched_pk_r{sfx}.png", dpi=160, facecolor=SURF)
    print(f"wrote figures/quijote_hr_matched_pk_r{sfx}.png for sims", list(data))
    for key, d in data.items():
        # crossings: the first shell (with >= 500 modes: the lowest shells scatter by more than 1%) beyond which the curve stays past
        # the mark -- the LAST shell inside the mark, so a single noisy shell cannot set it
        k = onp.asarray(d["k"]); p = onp.asarray(d["P_ratio_minus_1"]); r = onp.asarray(d["one_minus_r"]); nm = onp.asarray(d["n_modes"])
        def cross(bad):
            bad = bad & (nm >= 500)
            good = onp.nonzero(~bad & (nm >= 500))[0]
            return k[good[-1]] if len(good) and bad.any() and good[-1] < onp.nonzero(bad)[0][-1] else k[-1]
        k1, k3, kr = cross(p < -0.01), cross(p < -0.03), cross(r > 1e-3)
        print(f"  {key}: P within 1% to k = {k1:.2f}, 3% to {k3:.2f}; r > 0.999 to k = {kr:.2f}")


if __name__ == "__main__":
    main()
