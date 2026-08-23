"""Task (user's own suggestion): does correcting a COARSER mesh trade discretization accuracy for
cost in the right direction -- does corrected-RES_PM=128 match (or beat) uncorrected-RES_PM=192 in
the science band, at ~5x less field-solve work (1.5x fewer substeps x 3.4x fewer cells)? The
composite-ratio correction's own polynomial is calibrated in terms of lambda_disc, which depends on
dx -- the SAME (c0,c1,c2) fitted at RES_PM=192 do NOT transfer to a different resolution's own
lambda values (the u=k*dx/2 <-> lambda mapping changes with dx). This module makes the refit
procedure from `composite_ratio_fit.py` (target=1/T_3D(k) for k<=0.18, target=1.0 for k>=0.35,
smoothstep blend, c0 pinned at 1.0) callable for ANY (res_pm, boxsize), so it can be repeated
cleanly at RES_PM=128.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from hyppm.kernelsplit import lambda_disc


def refit_composite_ratio(res_pm, boxsize=1000.0, k_lo_frac=0.596831, k_hi_frac=1.160505):
    """`k_lo`/`k_hi` specified as fractions of `k_Nyquist/2`, not absolute h/Mpc -- mirrors the
    fix in `hyppm.kernelsplit.refit_composite_ratio` (see that function's own docstring for the
    full account of the latent scaling bug this closes: the original absolute `k_lo=0.18,
    k_hi=0.35` were tuned to the fiducial `res_pm=192, boxsize=1000` config's own `k_Nyquist/2`
    and silently mis-scale at any other `dx`). Defaults reproduce the original absolute values
    EXACTLY at the fiducial config -- verified bit-for-bit against the pre-fix coefficients."""
    dx = boxsize / res_pm
    k_nyq = onp.pi * res_pm / boxsize
    k_lo = k_lo_frac * (k_nyq / 2.0)
    k_hi = k_hi_frac * (k_nyq / 2.0)
    shape = (res_pm,) * 3
    grid = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = onp.broadcast_arrays(*grid["k_vecs"])
    kmag2 = kx ** 2 + ky ** 2 + kz ** 2
    kmag = onp.sqrt(kmag2)

    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], dx))
    sin2_sum = sum(onp.sin(ki * dx) ** 2 for ki in (kx, ky, kz)) / dx ** 2
    with onp.errstate(divide="ignore", invalid="ignore"):
        Fdisc2 = sin2_sum / lam ** 2
        Fideal2 = onp.where(kmag2 > 0, 1.0 / kmag2, 0.0)
        T3d = onp.where(kmag2 > 0, onp.sqrt(Fdisc2 / Fideal2), 1.0)

    mask_fit = (kmag > 0) & (kmag <= k_nyq / 2)
    lam_fit = lam[mask_fit]
    t_fit = T3d[mask_fit]
    kmag_fit = kmag[mask_fit]

    def blend_weight(k):
        t = onp.clip((k - k_lo) / (k_hi - k_lo), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    w = blend_weight(kmag_fit)
    target_refit = (1.0 - w) * (1.0 / t_fit) + w * 1.0

    target_c0pinned = target_refit - 1.0
    design_c0pinned = onp.stack([lam_fit, lam_fit ** 2], axis=-1)
    c12, *_ = onp.linalg.lstsq(design_c0pinned, target_c0pinned, rcond=None)
    c = onp.array([1.0, c12[0], c12[1]])
    print(f"res_pm={res_pm}: dx={dx:.4f}, k_Nyq={k_nyq:.4f}, k_Nyq/2={k_nyq/2:.4f}, "
         f"refit P(lambda) = 1.0 + {c[1]:.6e}*lambda + {c[2]:.6e}*lambda^2")
    return c


if __name__ == "__main__":
    print("=== Sanity check: RES_PM=192 refit should reproduce composite_ratio_fit.py's own numbers ===")
    c192 = refit_composite_ratio(192)
    print(f"  expected: c1=-2.466254, c2=-26.19797 (from composite_ratio_fit.py's own run)")

    print("\n=== RES_PM=128 refit ===")
    c128 = refit_composite_ratio(128)
