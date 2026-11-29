"""2 x 2 PRD-style slices of the z = 0 gas: density, pressure, temperature, entropy. FLUID_RESULTS sec 11.

usage: python plot_gas_slices.py [RUN_NPZ] [THICK_CELLS]
  default run = the gas_refbench run that matches RAMSES at field level (256^3, 500 Mpc/h, gas on the force mesh,
  minmod + 4th-order gradient). One-cell slice (1.95 Mpc/h) through the box centre by default.
Units: delta + 1; P / k_B [K cm^-3]; T [K]; entropy K = k_B T n_e^(-2/3) [keV cm^2] (the cluster convention).
Physical densities from Omega_b rho_crit h^2 (Quijote fiducial), mu = 0.59, mu_e = 1.14.
-> figures/gas_slices_<run>.{pdf,png}
"""
from __future__ import annotations

import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

BOX = 500.0
H, OMB = 0.6711, 0.049
MU, MU_E = 0.59, 1.14
M_P, K_B_KEV = 1.67262e-24, 8.617333e-8          # g; keV / K
RHO_CRIT0 = 1.87847e-29 * H ** 2                  # g cm^-3


def main(path, thick=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from hyppm.plotting.style import prd_rc
    from hyppm.balance_cmaps import balance_red
    _mpl = lambda c: c.to_mpl() if hasattr(c, "to_mpl") else c
    plt.rcParams.update(prd_rc())

    d = onp.load(path)
    rho = onp.asarray(d["gas_rho"], float)
    rho = rho / rho.mean()                        # delta + 1
    T = onp.asarray(d["gas_T"], float)
    n = rho.shape[0]
    rho_b = OMB * RHO_CRIT0 * rho                 # z = 0 physical baryon density, g cm^-3
    n_tot = rho_b / (MU * M_P)
    n_e = rho_b / (MU_E * M_P)
    P = n_tot * T                                 # P / k_B  [K cm^-3]
    K = K_B_KEV * T * n_e ** (-2.0 / 3.0)         # keV cm^2

    k0 = n // 2
    sl = slice(k0 - thick // 2, k0 - thick // 2 + thick)
    # mass-weighted slab averages for the intensive fields, plain average for density
    w = rho[:, :, sl]
    cut = lambda f, mw: ((f[:, :, sl] * w).sum(2) / w.sum(2) if mw else f[:, :, sl].mean(2)).T
    panels = [
        (cut(rho, False), r"$1+\delta_{\rm gas}$", _mpl(balance_red()), (0.1, 100.0)),
        (cut(P, True), r"$P/k_{\rm B}\ [{\rm K\,cm^{-3}}]$", "viridis", None),
        (cut(T, True), r"$T\ [{\rm K}]$", "inferno", (1e2, 1e8)),
        (cut(K, True), r"$K\ [{\rm keV\,cm^{2}}]$", "plasma", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.75), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    ext = (0, BOX, 0, BOX)
    for i, (ax, (img, lab, cmap, rng)) in enumerate(zip(axes.ravel(), panels)):
        pos = img[img > 0]
        lo, hi = rng if rng else (onp.percentile(pos, 1), onp.percentile(pos, 99.9))
        im = ax.imshow(onp.clip(img, lo * 1e-3, None), origin="lower", extent=ext, cmap=cmap,
                       norm=LogNorm(lo, hi), interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(lab)
        if i >= 2:
            ax.set_xlabel(r"$x\ [h^{-1}{\rm Mpc}]$")
        if i % 2 == 0:
            ax.set_ylabel(r"$y\ [h^{-1}{\rm Mpc}]$")
        ax.set_aspect("equal")
    tag = os.path.basename(path)[:-4]
    out = os.path.join(ROOT, "figures", f"gas_slices_{tag}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)
    print("->", out + ".{pdf,png}", f"| slice {thick} cell(s) = {thick * BOX / n:.2f} Mpc/h at z index {k0}")
    print(f"ranges: P/k {onp.percentile(P, 1):.3g}..{P.max():.3g} K cm^-3; K {onp.percentile(K, 1):.3g}..{K.max():.3g} keV cm^2; "
          f"T {T.min():.3g}..{T.max():.3g} K")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "/pscratch/sd/c/cjacobus/hyppm_runs/gasbench/ours_res256_gasr1_pc_minmod_grad4.npz"
    main(p, int(sys.argv[2]) if len(sys.argv) > 2 else 1)
