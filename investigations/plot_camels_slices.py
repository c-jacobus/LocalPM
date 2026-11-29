"""CAMELS IllustrisTNG CV_0 vs ours (identical IC phases), z = 0 slices: rows = TNG, ours without feedback, ours with
feedback runs; columns = gas density, mass-weighted temperature, pressure, DM density. FLUID_RESULTS sec 13.

usage: python plot_camels_slices.py [TAG ...] [--thick N]
  TAG = an `ours_<TAG>.npz` in RUNDIR (default: nofb + every fbsto_* run present). Slab of N cells (default 10 = 0.98 Mpc/h)
  through the box centre; identical colour ranges in every row. Needs the LagrangianCA python (cmap package for balance_red).
-> figures/camels_tng_slices.{pdf,png}
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
RUNDIR = "/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng"
BOX = 25.0
H, OMB = 0.6711, 0.049
MU = 0.59
M_P = 1.67262e-24
RHO_CRIT0 = 1.87847e-29 * H ** 2


def _cic(pos, n):
    g = onp.zeros((n,) * 3)
    u = onp.mod(pos, BOX) / (BOX / n)
    i0 = onp.floor(u).astype(onp.int64); f = u - i0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                onp.add.at(g, ((i0[:, 0] + dx) % n, (i0[:, 1] + dy) % n, (i0[:, 2] + dz) % n), w)
    return g


def load(tag):
    if tag == "tng":
        d = onp.load(os.path.join(RUNDIR, "truth_tng_cv0.npz"))
        return onp.asarray(d["gas"], float), onp.asarray(d["T_mw"], float), onp.asarray(d["dm"], float)
    d = onp.load(os.path.join(RUNDIR, f"ours_{tag}.npz"))
    rho = onp.asarray(d["gas_rho"], float)
    return rho, onp.asarray(d["gas_T"], float), _cic(onp.asarray(d["dm_pos"], float), rho.shape[0])


def label(tag):
    if tag == "tng":
        return r"IllustrisTNG"
    if tag == "nofb":
        return r"ours, no feedback"
    named = {"cool_uvb": r"ours, cooling + UVB", "cool_uvb_th": r"ours, + thermal fb",
             "cool_uvb_th_kin": r"ours, + kinetic AGN", "cool_rt_th_kin": r"ours, RT + bubbles",
             "tngcal2_eps0.032_ekin0.2": r"ours, TNG winds", "tngcal4_agn1": r"ours, TNG winds + BH AGN",
             "tngcal4_snonly": r"ours, TNG winds (thermal)"}
    if tag in named:
        return named[tag]
    s = tag.replace("fbsto_", "").replace("fbmean_", "mean, ")
    if "esn" in s:
        return r"ours, " + s.replace("esn", r"$\epsilon_{\rm SN}=").replace("_erf", r",\ \epsilon_{\rm rf}=") + "$"
    return r"ours, " + s.replace("_", " ")


def main(tags, thick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from hyppm.plotting.style import prd_rc
    from hyppm.balance_cmaps import balance_red, balance_blue
    _mpl = lambda c: c.to_mpl() if hasattr(c, "to_mpl") else c
    plt.rcParams.update(prd_rc())

    rows = []
    for t in ["tng"] + tags:
        g, T, dm = load(t)
        g = g / g.mean(); dm = dm / dm.mean()
        n = g.shape[0]; k0 = n // 2
        sl = slice(k0 - thick // 2, k0 - thick // 2 + thick)
        w = g[:, :, sl]
        mw = lambda f: ((f[:, :, sl] * w).sum(2) / onp.maximum(w.sum(2), 1e-30)).T
        P = OMB * RHO_CRIT0 * g / (MU * M_P) * T            # P / k_B [K cm^-3], z = 0 physical
        rows.append((t, [g[:, :, sl].mean(2).T, mw(T), mw(P), dm[:, :, sl].mean(2).T]))
        print(f"[slices] {t}: gas 1+d max {g.max():.3g}; T_mw {(g * T).sum() / g.sum():.3g} K; f(T>1e5) "
              f"{g[T > 1e5].sum() / g.sum():.3f}; f(T>1e7) {g[T > 1e7].sum() / g.sum():.3f}", flush=True)
    cols = [(r"$1+\delta_{\rm gas}$", _mpl(balance_red()), (0.1, 300.0)),
            (r"$T\ [{\rm K}]$", "inferno", (1e3, 3e7)),
            (r"$P/k_{\rm B}\ [{\rm K\,cm^{-3}}]$", "viridis", (1e-3, 1e2)),
            (r"$1+\delta_{\rm DM}$", _mpl(balance_blue()), (0.1, 300.0))]
    nr = len(rows)
    fig, axes = plt.subplots(nr, 4, figsize=(7.0, 1.72 * nr + 0.55), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)
    ext = (0, BOX, 0, BOX)
    for i, (t, imgs) in enumerate(rows):
        for j, (img, (lab, cmap, (lo, hi))) in enumerate(zip(imgs, cols)):
            ax = axes[i, j]
            im = ax.imshow(onp.clip(img, lo * 1e-3, None), origin="lower", extent=ext, cmap=cmap, norm=LogNorm(lo, hi),
                           interpolation="nearest")
            ax.set_aspect("equal"); ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20])
            if j == 0:
                ax.set_ylabel(label(t) + "\n" + r"$y\ [h^{-1}{\rm Mpc}]$", fontsize=7)
            if i == nr - 1:
                ax.set_xlabel(r"$x\ [h^{-1}{\rm Mpc}]$")
                cb = fig.colorbar(im, ax=axes[:, j], location="bottom", fraction=0.04, pad=0.01, aspect=18)
                cb.set_label(lab)
    out = os.path.join(ROOT, "figures", os.environ.get("CS_OUT", "camels_tng_slices"))
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
    print("->", out + ".{pdf,png}", f"| slab {thick} cells = {thick * BOX / 256:.2f} Mpc/h")


if __name__ == "__main__":
    a = sys.argv[1:]
    thick = 10
    if "--thick" in a:
        i = a.index("--thick"); thick = int(a[i + 1]); del a[i:i + 2]
    if not a:
        a = ["nofb"] + sorted(os.path.basename(p)[5:-4] for p in glob.glob(os.path.join(RUNDIR, "ours_fbsto_*.npz")))
    main(a, thick)
