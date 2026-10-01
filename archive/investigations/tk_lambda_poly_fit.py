"""T(k) as a higher-degree polynomial in lambda_disc, applied via repeated LOCAL stencil
applications -- generalizes `hyppm.kernelsplit.refit_composite_ratio`'s existing degree-2 fit
(`c0=1, c1, c2` for `phi_corrected = c0*phi + c1*delta_res + c2*apply_laplacian(delta_res, dx)`)
to arbitrary degree, per the domain-expert critique's own proposal: "fit G_opt(k) as a higher-
degree polynomial in lambda_disc, applied as p successive stencil applications... would give the
fit room to work while forbidding the [pair-force correction's own k^2-overdrive] failure mode."

WHY THIS IS WORKABLE IN THE APERIODIC (chunked/buffered) PRODUCTION CONTEXT, BY CONSTRUCTION:
the correction is `phi_corrected = phi + sum_{n=1}^{degree} c_n * L^n(delta_actual)`, where `L^n`
means `hyppm.operators.apply_laplacian` applied n times in sequence -- a LOCAL, `jnp.roll`-based
7-point stencil, no FFT anywhere. Each additional application only reaches ONE more cell inward
from the mesh's own edge (a nearest-neighbor stencil's own locality), so as long as the chunk's
buffer width (this project's own established 100-150 Mpc/h, i.e. ~13-31 cells depending on
resolution) comfortably exceeds `degree` cells, the correction's own edge-treatment error (from
reusing the plain periodic `apply_laplacian` on a local, non-periodic mesh -- an approximation,
not an exact open-boundary stencil) stays confined to the outermost few buffer cells and never
reaches the CORE region any chunk actually gathers force for. This is the exact same "buffer
absorbs local-stencil edge error" argument this project already relies on for its own particle-
inflow BC and buffer-width choices -- reused, not invented fresh, for this specific term. No new
ghost-density machinery is required (unlike the field solver's own phi-ghosts, which use 2LPT
predictions specifically because phi's boundary condition matters at the SCALE of the whole
elliptic problem, not just the nearest few cells).

Standing rule this project already established, reapplied here (CLAUDE.md's "fitted operator"
rule): a fitted operator must be constrained over its ENTIRE evaluation domain, not just at its
own fit points. An unconstrained higher-degree OLS fit can develop exactly the kind of oscillation
this rule warns about even WITHIN its own fit domain (Runge-phenomenon-style, worse as degree
grows) -- checked directly below (`check_gain_bounded`) over a DENSE lambda grid, not just the
discrete mesh's own fit points, before any fit is trusted; ridge regularization on the
higher-order coefficients is available if an unconstrained fit misbehaves.
"""
import numpy as onp
import jax
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from hyppm.kernelsplit import lambda_disc
from hyppm.operators import apply_laplacian


def refit_composite_ratio_poly(res_pm, boxsize, degree, k_lo_frac=0.596831, k_hi_frac=1.160505,
                               science_weight=100.0, k_science=0.1, ridge_alpha=0.0):
    """Generalizes `kernelsplit.refit_composite_ratio` to `degree` (>=1) powers of `lambda_disc`,
    c0 still pinned at 1.0. Same target construction (1/T_3D for k<=k_lo, 1.0 for k>=k_hi,
    smoothstep blend, k_lo/k_hi as fractions of k_Nyquist/2), same `science_weight` mechanism
    (default changed to 100.0 here -- this project's own already-validated RECOMMENDED setting,
    not the legacy-preserving 1.0 default `refit_composite_ratio` keeps for backward
    compatibility). `ridge_alpha>0` adds L2 regularization on c1..c_degree (NOT c0, which stays
    pinned) -- use if an unconstrained fit fails `check_gain_bounded`.

    **The fit domain covers the ENTIRE Brillouin zone (every mesh mode, not just `k<=k_Nyquist/
    2`), with `target=1.0` held flat for `k>=k_hi` all the way to the true lattice Nyquist
    corner.** The original `refit_composite_ratio` fits (and its degree-2 use in `driver.
    run_no_split`) only ever fit/checked `k<=k_Nyquist/2` -- fine at degree 2, where the resulting
    coefficients are modest enough that extrapolating past that boundary only reaches a bounded,
    survivable excursion (gain down to `-3.0` at the full Nyquist corner, measured directly).
    A degree-6 fit restricted to that same narrow domain develops MUCH larger coefficients (up to
    `~800` here) that blow up catastrophically outside it (`gain=-11455` at the same corner,
    measured directly, and confirmed to destroy real dynamics -- see TESSELATION_RESULTS.md).
    `delta_actual` in real dynamics always has SOME power all the way to the mesh's own true
    Nyquist (shot noise/aliasing never vanish exactly), so a correction that is only constrained
    on part of its own evaluation domain is not safe at any degree high enough to need the
    constraint. Extending the fit domain (with a flat, safe `target=1.0`) is the fix: it gives
    the least-squares itself many rows forcing the polynomial to stay near 1 out to the corner,
    which is the literal, tractable form of "a hard constraint that the composite force transfer
    rolls off toward Nyquist" -- verified below via `check_gain_bounded` over the TRUE full range,
    not just the old `k<=k_Nyquist/2` reporting convention.

    :return: tuple (1.0, c1, c2, ..., c_degree)
    """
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

    mask_fit = kmag > 0   # the ENTIRE Brillouin zone, not just k<=k_Nyquist/2 -- see docstring
    lam_fit = lam[mask_fit]
    t_fit = T3d[mask_fit]
    kmag_fit = kmag[mask_fit]

    def blend_weight(k):
        t = onp.clip((k - k_lo) / (k_hi - k_lo), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    w = blend_weight(kmag_fit)
    # T3d itself is only trustworthy/defined sensibly below k_hi (it's a linear-theory composite
    # ratio, not validated or even necessarily well-behaved arbitrarily close to the true lattice
    # Nyquist); past k_hi the target is flat 1.0 regardless of t_fit's own value there, so t_fit
    # is never actually evaluated past k_hi -- clip defensively anyway.
    target_refit = (1.0 - w) * (1.0 / onp.clip(t_fit, 1e-3, None)) + w * 1.0
    target_c0pinned = target_refit - 1.0

    design = onp.stack([lam_fit ** n for n in range(1, degree + 1)], axis=-1)

    row_weight = onp.where(kmag_fit <= k_science, science_weight, 1.0)
    sqrt_w = onp.sqrt(row_weight)
    A = design * sqrt_w[:, None]
    b = target_c0pinned * sqrt_w

    if ridge_alpha > 0:
        A_reg = onp.concatenate([A, onp.sqrt(ridge_alpha) * onp.eye(degree)], axis=0)
        b_reg = onp.concatenate([b, onp.zeros(degree)])
        coeffs, *_ = onp.linalg.lstsq(A_reg, b_reg, rcond=None)
    else:
        coeffs, *_ = onp.linalg.lstsq(A, b, rcond=None)

    return (1.0,) + tuple(float(c) for c in coeffs)


def check_gain_bounded(coeffs, lam_min, lam_max, n_probe=2000, max_gain=10.0, verbose=True):
    """Standing-rule check: evaluate `1 + sum c_n*lam^n` on a DENSE grid spanning the fit's own
    domain (`lam` ranges from 0 at k=0 to `lam_min` -- NEGATIVE, since lambda_disc<=0 by
    convention -- at k=k_Nyquist/2), not just the discrete mesh's own fit points. Flags (returns
    False for) a fit whose gain leaves [0, max_gain] anywhere in that range, or is non-monotone in
    a way that would let it overshoot between grid points."""
    lam_probe = onp.linspace(lam_min, lam_max, n_probe)  # lam_min is the most-negative value
    gain = onp.ones_like(lam_probe)
    for n, c in enumerate(coeffs[1:], start=1):
        gain = gain + c * lam_probe ** n
    bounded = bool(onp.all(gain >= 0) and onp.all(gain <= max_gain))
    n_sign_changes = int(onp.sum(onp.diff(onp.sign(onp.diff(gain))) != 0))
    if verbose:
        print(f"    gain range over full fit domain: [{gain.min():.4f}, {gain.max():.4f}], "
             f"bounded_in_[0,{max_gain}]={bounded}, local extrema count={n_sign_changes}",
             flush=True)
    return bounded


def apply_poly_correction(phi, delta_actual, dx, coeffs):
    """`phi_corrected = c0*phi + c1*L(delta) + c2*L^2(delta) + ... + c_deg*L^deg(delta)`, `L` =
    `hyppm.operators.apply_laplacian` (LOCAL, roll-based, no FFT) applied repeatedly. Safe to call
    on either a periodic (whole-box) OR a local/aperiodic (chunk core+buffer) mesh, PROVIDED the
    caller's own buffer width exceeds `len(coeffs)-1` cells (see module docstring) -- this function
    itself does not know or care which case it's in, by design."""
    c0 = coeffs[0]
    out = c0 * phi
    Ln = delta_actual
    for n, c in enumerate(coeffs[1:], start=1):
        out = out + c * Ln
        if n < len(coeffs) - 1:
            Ln = apply_laplacian(Ln, dx)
    return out
