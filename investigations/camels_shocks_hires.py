"""High-resolution side-by-side shock figure (FLUID_RESULTS sec 17.3): per CAMELS code a row of four full-resolution 256^3 slices,
code T | ours T | code Mach | ours Mach; temperature mass-weighted over the slab, Mach the slab maximum of the Ryu et al. shock map of
camels_phase_shocks (identical smoothing and finder for every code). Mach in greyscale with non-shock cells (M = 0) black; colour bars
below the columns.

usage: python camels_shocks_hires.py [LABEL] [SLAB_CELLS]     (ours = fitfields_<code>_<LABEL>.npz; default s96, 2 cells)
-> code-comp/camels_shocks_hires_<LABEL>.{pdf,png}
"""
from __future__ import annotations

import os
import sys

import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_phase_shocks as ps  # noqa: E402

ROOT = ps.ROOT


def main(label, w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, ListedColormap
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    grey = plt.get_cmap("gray")
    mach_cm = ListedColormap(grey(onp.linspace(0.28, 1.0, 256)))   # weakest shock dark grey, distinct from the black M = 0 cells
    mach_cm.set_bad("black")
    nT, nM = LogNorm(1e3, 3e7), LogNorm(1.0, 30.0)
    rows = []
    for s in ps.SUITES:
        rc, Tc, vc = ps.load_code(s)
        ro, To, vo = ps.load_ours(f"{s}_{label}")
        Mc, Mo = ps.shocks(rc, Tc, vc), ps.shocks(ro, To, vo)
        n = rc.shape[0]
        sl = slice(n // 2 - w // 2, n // 2 - w // 2 + w)
        slab = lambda f, m: ((f[:, :, sl] * m[:, :, sl]).sum(2) / onp.maximum(m[:, :, sl].sum(2), 1e-30)).T
        mx = lambda M: (lambda x: onp.where(x > 0, x, onp.nan))(M[:, :, sl].max(2).T)
        rows.append((s, slab(Tc, rc), slab(To, ro), mx(Mc), mx(Mo)))
        print(f"[hires] {s}: shock cells in slab code {onp.isfinite(rows[-1][3]).mean():.3f} ours {onp.isfinite(rows[-1][4]).mean():.3f}", flush=True)
    fig = plt.figure(figsize=(7.0, 5.75))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.055], hspace=0.06, wspace=0.03, left=0.035, right=0.985, top=0.955, bottom=0.085)
    ext = (0, 25, 0, 25)
    titles = ("{s}", "ours", "{s}", "ours")
    for i, (s, Tc, To, Mc, Mo) in enumerate(rows):
        for j, img in enumerate((Tc, To, Mc, Mo)):
            a = fig.add_subplot(gs[i, j])
            if j < 2:
                im = a.imshow(onp.clip(img, nT.vmin, None), origin="lower", extent=ext, cmap="inferno", norm=nT, interpolation="nearest")
                imT = im
            else:
                im = a.imshow(img, origin="lower", extent=ext, cmap=mach_cm, norm=nM, interpolation="nearest")
                imM = im
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title((r"code $T$", r"ours $T$", r"code Mach", r"ours Mach")[j], fontsize=8, pad=3)
            if j == 0:
                a.set_ylabel(s, fontsize=8)
            if i == 2 and j == 0:
                a.plot([1.5, 6.5], [1.5, 1.5], c="w", lw=1.2)
                a.text(4.0, 2.2, r"$5\,h^{-1}{\rm Mpc}$", c="w", ha="center", va="bottom", fontsize=6)
    cT = fig.colorbar(imT, cax=fig.add_subplot(gs[3, 0:2]), orientation="horizontal")
    cT.ax.tick_params(labelsize=7)
    cT.set_label(r"$T\ [{\rm K}]$ (mass-weighted)", fontsize=8)
    cM = fig.colorbar(imM, cax=fig.add_subplot(gs[3, 2:4]), orientation="horizontal", ticks=[1, 2, 3, 5, 10, 20, 30])
    cM.ax.tick_params(labelsize=7)
    cM.ax.set_xticklabels([r"$1$", r"$2$", r"$3$", r"$5$", r"$10$", r"$20$", r"$30$"])
    cM.set_label(r"shock Mach number $M$ (black: no shock)", fontsize=8)
    out = os.path.join(ROOT, "code-comp", f"camels_shocks_hires_{label}")
    fig.savefig(out + ".pdf", dpi=600); fig.savefig(out + ".png", dpi=400)
    print("->", out + ".{pdf,png}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "s96", int(a[1]) if len(a) > 1 else 2)
