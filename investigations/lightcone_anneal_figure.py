"""Figure for the lightcone MAP/anneal (`lightcone_hmc_mosaic.py`, LH_MODE=anneal): the initial field of
the truth and of the anneal's current state through the observer plane (both Gaussian-smoothed, same
scale, cmocean:balance), and the per-shell r and A along the run.

    python lightcone_anneal_figure.py TAG C [SMOOTH_MPC]     (reads LH_NCH like the runner; CPU only)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    tag, C = sys.argv[1], int(sys.argv[2])
    sm = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
    import jax
    jax.config.update("jax_enable_x64", True)
    from hyppm.lightcone import chunk_hmc_mosaic as M
    from scipy.ndimage import gaussian_filter
    from cmap import Colormap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nch = int(os.environ.get("LH_NCH", 4))
    M.N_P = int(os.environ.get("LH_NP", 16))
    run = M.RUNS / f"lightcone_hmc_mosaic_{tag}"
    G = M.make_global(C, M.gf.load_pk(), M.hc.build_cosmo(), nz_chunks=1, nxy_chunks=nch)
    shape = G["shape"]
    dL_true = onp.asarray(jax.jit(G["ics"])(jax.random.normal(jax.random.PRNGKey(0), shape, M.DT))[0])
    dL_map = onp.load(run / "anneal_dL.npy")
    h = json.load(open(run / "anneal.json"))["history"]
    iz = shape[2] // 2
    dx = M.DX
    sl = lambda a: gaussian_filter(a[:, :, iz - 2:iz + 3].mean(-1), sm / dx, mode="wrap")
    t, mm = sl(dL_true), sl(dL_map)
    s = t.std()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 12, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    fig = plt.figure(figsize=(17, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
    ext = [0, shape[0] * dx, 0, shape[1] * dx]
    cm = Colormap("cmocean:balance").to_mpl(N=1024)
    for j, (a, ttl) in enumerate(((t, "truth"), (mm, f"anneal, iteration {h[-1]['it']} (stop {h[-1]['stop']}/12)"))):
        ax = fig.add_subplot(gs[j])
        im = ax.imshow(a.T / s, origin="lower", extent=ext, cmap=cm, vmin=-3, vmax=3, interpolation="nearest")
        ax.plot([shape[0] * dx / 2], [shape[1] * dx / 2], "k+", ms=10, mew=1.3)
        ax.add_patch(plt.Circle((shape[0] * dx / 2, shape[1] * dx / 2), 0.5 * shape[0] * dx, fill=False, ls="--", lw=0.9))
        ax.set_title(rf"$\delta_{{\rm IC}}/\sigma_{{\rm truth}}$, {ttl}  (smoothed {sm:g} $h^{{-1}}$Mpc)", fontsize=12)
        ax.set_xlabel(r"$x\ [h^{-1}{\rm Mpc}]$")
        ax.set_ylabel(r"$y\ [h^{-1}{\rm Mpc}]$")
    fig.colorbar(im, ax=fig.axes[:2], shrink=0.8, label=r"$\delta_{\rm IC}/\sigma$")
    ax = fig.add_subplot(gs[2])
    it = [e["it"] for e in h]
    r = onp.array([e["r"] for e in h])
    A = onp.array([e["A"] for e in h])
    lab = ["0.025-0.058", "0.058-0.133", "0.133-0.305", "0.305-0.701"]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    for i in range(4):
        ax.plot(it, r[:, i], color=cols[i], lw=2, label=rf"$r$, $k$ {lab[i]}")
        ax.plot(it, A[:, i], color=cols[i], lw=1.2, ls="--")
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$r$ (solid), $A$ (dashed) of $\delta_{\rm IC}$ vs truth")
    ax.legend(frameon=False, fontsize=9)
    out = Path(__file__).resolve().parent.parent / "results" / f"lightcone_anneal_{tag}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
