"""Comparison figure: what each LOS-deposit method actually paints, at z=0.

Rows: real-space `delta_g` (no RSD shift, no dispersion -- IDENTICAL for every method by
construction, since the dispersion kernel only enters redshift space, so it doubles as the
un-smeared reference), redshift-space `delta_g^s`, and the redshift-space residual against the
exact per-particle stencil. Columns: the deposit methods.

The slice plane is x-z, i.e. it CONTAINS the line of sight (vertical). The transverse x-y plane
cannot show any of this: with the LOS perpendicular to the page both the Kaiser shift and the FoG
move mass into and out of the slice.

The dynamics are run ONCE and only the deposit differs between columns, so nothing else can
contaminate the comparison.
"""
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from hyppm.inference import heft_common as hc
from hyppm import hyperbolic
from hyppm.inference.heft_rsd_forward import build_q_grid, CS, WORDER, LOS
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import (deposit_plain, deposit_los_dispersion, deposit_los_gauss_exact,
                           deposit_los_binned, build_los_svd_basis, deposit_los_svd)
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.run_no_split_smooth import run_no_split_at_s

RES, BOX, N_S = int(sys.argv[1]) if len(sys.argv) > 1 else 128, 250.0, 8.0
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
OUTDIR = Path(__file__).resolve().parent.parent / "results"
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
DIV = LinearSegmentedColormap.from_list("hyppm_div", [
    "#1b529a", "#6ba3e0", "#d7e6f7", "#fcfcfb", "#f7d6c4", "#eb9a6f", "#a33d10"])
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.labelsize": 13, "axes.titlesize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.linewidth": 1.2, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def main():
    dx = BOX / RES
    lam = onp.pi / (2 * dx)
    cosmo = hc.build_cosmo()
    q = build_q_grid(RES, BOX).reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    growth = float(cosmo.Dplusda(1.0)); aH = 100.0 * float(cosmo.E(1.0))
    _s2x, x2s, _lp, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    s_hat = draw(onp.random.default_rng(0))
    dL = jnp.fft.irfftn(s_hat, s=(RES,) * 3)
    psi_1, _ = fft_2lpt(dL, BOX)
    out = run_no_split_at_s(cosmo, q, psi_1.reshape(-1, 3), 0.0, BOX, RES, hc.A_INI, 1.0, N_S,
                            cs=CS, tau=tau, dtype_num=64, worder=WORDER, n_max=8)
    x_real = q + wrap_pm_diff(out["pos"] - q, BOX)
    pos_s = x_real + jnp.sum(out["pi"] * LOS, -1, keepdims=True) * growth * LOS
    ops = build_operators_jax(dL, BOX, lam)
    sx = (sigma_v_lagrangian(ops, **DISP) / aH).reshape(-1)
    w = sum(ARMS["full"][n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
    sig_np = onp.asarray(sx)
    print(f"RES={RES}: sigma_x/dx median {onp.median(sig_np)/dx:.2f}, max {sig_np.max()/dx:.2f}")

    d_real = onp.asarray(deposit_plain(x_real, w, RES, BOX, worder=WORDER))
    sb = onp.geomspace(sig_np.min() * 0.98, sig_np.max() * 1.02, 6)
    cols = [
        ("exact stencil\n(21-33 scatters)",
         lambda: deposit_los_gauss_exact(pos_s, w, LOS, sx, RES, BOX, n_cells=24, worder=WORDER)),
        ("Gauss--Hermite $n_q$=7\n(7 scatters)",
         lambda: deposit_los_dispersion(pos_s, w, LOS, sx, RES, BOX, n_q=7, worder=WORDER)),
        ("$\\sigma$-binned $B$=6\n(6 scatters)",
         lambda: deposit_los_binned(pos_s, w, sx, RES, BOX, sb, worder=WORDER)),
        ("SVD rank 5\n(6 scatters)",
         lambda: deposit_los_svd(pos_s, w, sx, RES, BOX,
                                 build_los_svd_basis(sig_np, dx, n_cells=24, n_modes=5),
                                 worder=WORDER)),
    ]
    fields = []
    for name, f in cols:
        fields.append((name, onp.asarray(jax.lax.stop_gradient(f()))))
        print(f"  deposited: {name.splitlines()[0]}")
    ref = fields[0][1]
    yc = RES // 2

    def st(a):
        return onp.arcsinh(a)

    nc = len(cols)
    M_L, M_R, M_B, M_T, P = 1.05, 0.16, 1.30, 1.10, 3.05
    W = M_L + P * nc + M_R
    H = M_B + P * 3 + M_T
    fig = plt.figure(figsize=(W, H), dpi=190)
    lo, hi = st(ref[:, yc, :]).min(), st(ref[:, yc, :]).max()
    rmax = max(abs(onp.percentile((f - ref)[:, yc, :], [0.2, 99.8])).max()
               for _n, f in fields[1:])
    ext = [0, BOX, 0, BOX]
    for c, (name, f) in enumerate(fields):
        for r in range(3):
            ax = fig.add_axes([(M_L + P * c) / W, (M_B + P * (2 - r)) / H,
                               P / W * 0.965, P / H * 0.965])
            if r == 0:
                img, cm, kw = st(d_real[:, yc, :]).T, SEQ, dict(vmin=lo, vmax=hi)
            elif r == 1:
                img, cm, kw = st(f[:, yc, :]).T, SEQ, dict(vmin=lo, vmax=hi)
            else:
                img, cm, kw = (f - ref)[:, yc, :].T, DIV, dict(vmin=-rmax, vmax=rmax)
            ax.imshow(img, origin="lower", extent=ext, cmap=cm, interpolation="nearest",
                      aspect="auto", **kw)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.minorticks_off()
            if c == 0:
                ax.set_ylabel([r"real space  $\delta_g$",
                               r"redshift space  $\delta_g^{\,s}$",
                               r"residual  $\delta_g^{\,s}-$exact"][r] + "\n"
                              + r"$z_{\rm LOS}$ [$h^{-1}$Mpc]", fontsize=11.5)
            else:
                ax.tick_params(labelleft=False)
            if r == 2:
                ax.set_xlabel(r"$x$  [$h^{-1}$Mpc]")
            else:
                ax.tick_params(labelbottom=False)
            if r == 0:
                ax.set_title(name, fontsize=12.5)
            if r == 2 and c > 0:
                rms = (f - ref)[:, yc, :].std() / ref[:, yc, :].std()
                ax.text(0.035, 0.96, f"slice rms {rms:.2%}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=10.5)
    fig.suptitle("LOS deposit methods at $z=0$: identical dynamics, only the deposit differs",
                 fontsize=15, y=1.0 - 0.38 / H)
    fig.text(0.5, 0.22 / H,
             f"$L$={BOX:.0f} $h^{{-1}}$Mpc, RES={RES}, $N_s$={int(N_S)}, TSC, "
             f"$\\sigma(v_\\parallel)$=300 km/s; $\\sigma_x/dx$ median "
             f"{onp.median(sig_np)/dx:.2f}, max {sig_np.max()/dx:.2f}.  Slice plane contains the "
             f"line of sight ($z$, vertical); native {RES}$^2$ px, no smoothing.\n"
             f"Real space is the same field in every column by construction -- the dispersion "
             f"kernel enters only in redshift space -- so it doubles as the un-smeared "
             f"reference.\n"
             f"Residuals share one symmetric scale. 3D rms vs the exact stencil: "
             f"Gauss--Hermite 33.3%, $\\sigma$-binned 1.81%, SVD rank 5 0.066%.",
             ha="center", color="0.25", fontsize=10.2, linespacing=1.65)

    out_p = OUTDIR / f"paint_deposit_compare_res{RES}_z0.png"
    fig.savefig(out_p, dpi=190)
    print(f"saved {out_p}")
    print("\n  redshift-space residual vs exact stencil (whole 3D field):")
    for name, f in fields[1:]:
        print(f"    {name.splitlines()[0]:34s} rms {(f-ref).std()/ref.std():8.3%}   "
              f"max |dev| {onp.abs(f-ref).max()/onp.abs(ref).max():8.3%}")


if __name__ == "__main__":
    main()
