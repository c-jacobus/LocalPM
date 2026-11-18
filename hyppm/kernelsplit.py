"""Range-based force split: long-range (smooth, global) + short-range (compact, local) Green's
function decomposition of the FULL nonlinear force.

ADDS TO, DOES NOT REPLACE, `forcesplit.py`'s analytic-2LPT + hyperbolic-residual (order-based)
split -- both modules coexist; `forcesplit.py` and the original `driver.run` are unchanged and all
of tests/test_b through test_e still exercise that scheme unmodified. This module implements the
alternative architecture investigated after finding that the order-based split does not telescope:
Poisson is linear in delta, so exactness requires the base channel to supply G[delta_2lpt] exactly,
and the production 2LPT force (Rampf, List & Hahn 2025 Eq. 3.13) is only its 2nd-order truncation.
At z=0 the missing higher-order terms are O(1), not a small correction -- confirmed by an
elliptic-limit ablation (rules out the hyperbolic solver's dynamics), a fully spectral ablation
(rules out residual-channel discretization), a coefficient ablation (rules out the analytic
force's own coefficients -- the (E-D^2) formula was in fact empirically BEST at low k, not the
problem), and a BullFrog-step-count scan (rules out time resolution). None of those numerical axes
moved the z=0, k>=0.3-0.5 h/Mpc mismatch; only replacing the split itself did, by ~60x in 1-r(k) at
k<0.75 in a full BullFrog dynamical comparison against DISCO-DJ's own FFT reference. See
RESULTS.md ("sixth session") for the full investigation and validation numbers.

This module splits the GREEN'S FUNCTION by range, not the density by perturbative order:

    G_long(k)  = G(k) exp(-k^2 rs^2)
    G_short(k) = G(k) [1 - exp(-k^2 rs^2)]

with G(k) the ordinary Poisson Green's function (DISCO-DJ's inv_laplace_kernel, order=0; DISCO-DJ
normalisation grad^2 phi = delta). G_long + G_short = G identically for ANY density (verified as a
static algebraic identity by `tests/gate_kernelsplit_completeness.py`) -- there is no perturbative
order and no truncation anywhere in this split, so BullFrog's exact elliptic relation
grad.A|_x_mis = -delta(x_mis) (Rampf, List & Hahn 2025 Eq. 4.9) holds EXACTLY by construction, for
the genuinely nonlinear density, with no analytic 2LPT correction term needed in the dynamics at
all. (2LPT is still used, unchanged, to generate the INITIAL conditions at a_ini via
`forcesplit.psi_2lpt` -- a separate, standard, orthogonal choice from what force drives the
subsequent evolution.)

Long-range channel: solved via FFT. DESIGN.md's original "no FFT except the one-off warm start"
mandate is deliberately relaxed here -- the long-range channel is smooth/global by construction,
so an FFT is unavoidable in some form; the goal is to make it CHEAP (a coarse mesh), not to
eliminate it. The current implementation runs the FFT on the same fine force mesh as the
short-range channel -- a known, flagged cost item, not yet the coarse-mesh optimization the design
intends (a local-only restrict/prolongate proxy for the Gaussian filter was tried and found not
yet accurate enough at intermediate k; see RESULTS.md).

Short-range channel: solved via hyppm's own damped-wave relaxation (`hyperbolic.step`, UNCHANGED
from the original design -- it never had any 2LPT-specific content), sourced by the density's
short-range (high-pass) component, run for a FIXED substep count `n_sub` tied to the compact
kernel's own cutoff radius `r_cut` (NOT to the BullFrog step's own Delta-eta, and not via critical
damping of a box-scale k_split -- there is no box-scale mode in this channel by construction, so
neither concept applies). Local central-difference gradient force extraction, exactly as in the
original `forcesplit.hyperbolic_acceleration`.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import functools

import numpy as onp
import jax
import jax.numpy as jnp

gather = _optional('discodj.core.scatter_and_gather', 'gather')
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')
inv_laplace_kernel, gradient_kernel = _optional('discodj.core.kernels', 'inv_laplace_kernel', 'gradient_kernel')

from . import hyperbolic
from .operators import gradient

__all__ = [
    "green_split_kernels", "long_range_force", "short_range_source",
    "short_range_relaxation", "short_range_acceleration",
    "default_n_sub", "default_tau", "lambda_disc", "refit_composite_ratio", "D1_symbol",
    "screened_split_kernels", "long_range_force_screened",
    "long_range_force_matched", "assert_momentum_conserved",
]
# The coarse-mesh telescoped long channel (windowed_sinc_kernel, local_restrict, prolongate,
# band_kernel_hat, long_range_force_telescoped) moved to hyppm/attic/telescoped_long_channel.py
# (RESULTS.md, "fifteenth session") -- superseded by driver.run_no_split, kept there (not deleted)
# in case Claim B (memory retirement, needs cs<<c) is revisited. lambda_disc and D1_symbol stay
# here since they're used by both this module and the attic module.


def green_split_kernels(shape, boxsize, rs, dtype_num=64):
    """(G_long_hat, G_short_hat): potential Green's functions on an rfftn grid for shape `shape`.

    G_hat is DISCO-DJ's own inv_laplace_kernel (order=0), solving grad^2 phi = delta with the zero
    mode set to zero (matches driver.fft_poisson_solve's convention). G_long_hat + G_short_hat =
    G_hat identically (to floating-point precision), independent of any density -- verified as a
    static algebraic identity by the kernel-split completeness gate.
    """
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    filt = jnp.exp(-k2 * rs ** 2)
    return G_hat * filt, G_hat * (1.0 - filt)


def force_from_ghat(delta, G_hat, boxsize, pos, res, n_part_tot, dtype_num=64, worder=2, grad_order=4):
    """Shared plumbing: FFT-solve a given potential Green's function G_hat against delta, take its
    order-`grad_order` spectral gradient, gather at pos. Used for both the Gaussian long channel
    (`long_range_force`) and the lambda_disc-consistent screened long channel."""
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fphi = G_hat * jnp.fft.rfftn(delta)
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
    return jnp.stack([
        gather(grids[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


def long_range_force(delta, boxsize, rs, pos, res, n_part_tot, dtype_num=64, worder=2, grad_order=4):
    """Long-range force: FFT solve of the Gaussian-filtered Green's function, gathered at pos.

    :param delta: density contrast on the force mesh, shape (res,)*dim
    :param rs: long-range smoothing scale (Mpc/h)
    :param pos: particle (or mid-step) positions to gather the force at
    :return: A_long, shape (n_part_tot, dim)
    """
    G_long_hat, _ = green_split_kernels(delta.shape, boxsize, rs, dtype_num=dtype_num)
    return force_from_ghat(delta, G_long_hat, boxsize, pos, res, n_part_tot,
                           dtype_num=dtype_num, worder=worder, grad_order=grad_order)


def long_range_force_screened(delta, boxsize, dx, mu, pos, res, n_part_tot, dtype_num=64, worder=2, grad_order=4):
    """Long-range force for the lambda_disc-consistent screened kernel (see
    `screened_split_kernels`) -- validated to reduce both phase and amplitude mismatch vs the
    Gaussian split in a full dynamical comparison (RESULTS.md, "P2-C"): 1-r(k) at k<0.75 drops
    from 0.0077 to 0.0050, |P_ratio-1| from 0.233 to 0.196."""
    G_long_hat, _ = screened_split_kernels(delta.shape, boxsize, dx, mu, dtype_num=dtype_num)
    return force_from_ghat(delta, G_long_hat, boxsize, pos, res, n_part_tot,
                           dtype_num=dtype_num, worder=worder, grad_order=grad_order)


def short_range_source(delta, boxsize, rs, dtype_num=64):
    """delta_short = delta - ifft(exp(-k^2 rs^2) * fft(delta)): the high-pass complement of delta,
    fed to the local relaxation as its source. delta_short + delta_long = delta exactly (linearity
    of the Fourier filter), so the two force channels recombine into the exact total force to the
    extent each channel's own sub-solve is accurate -- a genuine, gated numerical question; unlike
    the order-based split, there is no perturbative-order gap left in which an O(1) error can hide.
    """
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    filt = jnp.exp(-k2 * rs ** 2)
    delta_long = jnp.fft.irfftn(filt * jnp.fft.rfftn(delta), s=shape)
    return delta - delta_long


def short_range_relaxation(phi_short, phi_short_prev, delta_short, dx, deta, cs, tau, n_sub,
                           inverse=False, mu=0.0):
    """Run hyppm's own damped-wave relaxation (`hyperbolic.step`/`step_inverse`, unmodified) for
    n_sub substeps, sourced by delta_short. Warm-started from (phi_short, phi_short_prev) carried
    across BullFrog steps. n_sub is fixed by the short-range channel's own cutoff radius
    (`default_n_sub`), not by the BullFrog step's own Delta-eta -- there is no per-step CFL
    bookkeeping here because the short-range channel has no box-scale mode to resolve.

    :param inverse: if True, apply hyperbolic.step_inverse n_sub times instead (Gate-D-style
        reversibility: undoes a forward call with the same arguments)
    :param mu: screening mass (0.0 = Gaussian-split default; > 0 for the screened kernel, see
        `screened_split_kernels` -- the relaxation's steady state must use the SAME mu as whatever
        G_short_hat the long channel was built to complement, or the two channels don't telescope
        (this was diagnosed and fixed in RESULTS.md's "B3" investigation).
    :return: (phi_short, phi_short_prev) after n_sub (inverse) substeps
    """
    step_fn = hyperbolic.step_inverse if inverse else hyperbolic.step

    def body(carry, _):
        a, b = carry
        return step_fn(a, b, delta_short, dx, deta, cs, tau, mu=mu), None

    (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=n_sub)
    return phi_short, phi_short_prev


def lambda_disc(k_vecs, dx):
    """Fourier symbol of `operators.apply_laplacian`'s own compact 7-point stencil:
    -(4/dx^2) sum_i sin^2(k_i dx / 2). Differs from the continuum symbol -k^2 by an amount that
    grows toward each axis's own Nyquist -- see RESULTS.md's "B3" investigation, which found this
    mismatch (continuum-FFT long channel vs discrete-stencil relaxation) as a genuine, anisotropic
    (axis-aligned worse than diagonal within a k-shell) contributor to the split's residual error.
    """
    return -(4.0 / dx ** 2) * sum(jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)


@functools.lru_cache(maxsize=None)  # memoized per this function's OWN docstring ("call it ONCE
# per configuration, not per step or per substep") -- `run_chunk` was calling it fresh on every
# invocation, violating that; also makes this function safe to reach from inside a jax.jit trace
# (the raw, uncached body does a non-jittable onp.asarray() on a jax array and raises
# TracerArrayConversionError under tracing -- confirmed directly while jit-wrapping `forward` for
# a different reason, see ATLAS_WIENER_WARMSTART.md sec 9.5) AS LONG AS it is warmed by one real,
# eager call at the same (res_pm, boxsize) before the first traced call -- lru_cache intercepts
# before the function body runs, so a cache hit never touches the non-jittable code path.
def refit_composite_ratio(res_pm, boxsize, k_lo_frac=0.596831, k_hi_frac=1.160505,
                          science_weight=1.0, k_science=0.1):
    """Local polynomial correction for the FD-vs-spectral composite-ratio (`u*cot(u)`) systematic
    every finite-difference PM force carries (CLAUDE.md, "eighteenth session" correction; the
    refit mechanism resolving the original correction's own `k~0.18`-`k_Nyquist/2` regression is
    documented in RESULTS.md, "the 1-r regression and the S4 surprise, resolved"). Returns
    `(c0, c1, c2)` for `phi_corrected = c0*phi + c1*delta_res + c2*apply_laplacian(delta_res, dx)`
    (see `driver.run_no_split`'s own `apply_correction` parameter for how these are used) --
    `c0` PINNED at 1.0 (known exactly at `lambda_disc=0`; an unpinned fit trades it away for a
    marginally better aggregate fit, regressing the k<0.1 science band -- verified, not assumed).

    RESOLUTION-DEPENDENT: the fit is calibrated in terms of `lambda_disc`, itself a function of
    `dx=boxsize/res_pm` -- refit fresh for whatever `(res_pm, boxsize)` this is called with, never
    reuse coefficients fit at a different resolution (the mesh-cost-tradeoff investigation found
    the correction does not transfer usefully across resolutions on its own). This is a one-time,
    non-jittable numpy computation over the mesh's own k-grid (cheap relative to the dynamics it
    corrects -- verified negligible even at res_pm=512); call it ONCE per configuration, not per
    step or per substep.

    Target: `1/T_3D(k)` for `k<=k_lo` (the range T_3D, the exact 3D shell-averaged composite
    ratio, is validated against measured dynamics), `1.0` for `k>=k_hi` (T_3D itself diverges from
    the MEASURED dynamical ratio above `k~0.18`; extrapolating it further injects spurious high-k
    force), smoothstep-blended in between -- fit only over `k<=k_Nyquist/2` (this project's own
    reporting convention: quoting P(k)/r(k) results past this point is inflated by
    unrepresentable modes, not a real discrepancy).

    `k_lo`/`k_hi` are specified as FRACTIONS of `k_Nyquist/2` (`k_lo_frac`, `k_hi_frac`), not
    absolute `h/Mpc` -- a genuine latent bug, caught by a later critique: the ORIGINAL fixed
    absolute values (`k_lo=0.18, k_hi=0.35`) were tuned against this project's own fiducial
    `res_pm=192, boxsize=1000` config, where `k_Nyquist/2=0.302` -- i.e. `k_hi` sits just PAST that
    config's own fit-domain edge, so the blend never fully saturates within the fit and no long
    flat "target=1.0" tail exists to dilute it. At any OTHER `dx` (e.g. a finer mesh, where
    `k_Nyquist/2` is larger), the SAME absolute `k_hi=0.35` would leave a large uncorrected tail
    inside the fit domain, silently regressing the correction (confirmed directly: this exact
    failure mode broke an analogous fit for the 2LPT/phi2 correction at `res=256, boxsize=500,
    k_Nyquist/2=0.804`, RESULTS.md). The defaults here (`k_lo_frac=0.596831, k_hi_frac=1.160505`)
    are chosen to reproduce the ORIGINAL absolute values (`0.18, 0.35`) EXACTLY at the fiducial
    config -- this is a pure re-parametrization, verified to reproduce the fiducial `(c0,c1,c2)`
    and the full dynamical accuracy numbers bit-for-bit; only OTHER resolutions' behavior changes
    (correctly, not silently).

    `science_weight` (default `1.0`, preserving the original unweighted fit EXACTLY): weight
    applied to fit-domain modes with `k<=k_science` in the least-squares objective, per
    `MOVING_MESH_IMPLEMENTATION.md`/`NEXT_STEPS_2LPT_AND_SAMPLER.md`'s "weighted-refit" finding --
    the plain equal-per-mode-weighted fit is dominated by the much larger number of modes above
    `k_science` (a "sliver geometry" effect: `lambda_disc~k^2` compresses `k<0.1` into a tiny
    fraction of the fit variable's own range), so equal weighting effectively starves the
    science band of influence over the fit. `science_weight=100.0` was measured to improve BOTH
    the science band AND the wide band simultaneously (unlike narrowing the taper, which regresses
    both) -- `k<0.1` `max|P_ratio-1|` `2.485%->1.394%` (44% smaller), `k<=k_Nyquist/2`
    `4.919%->2.633%` (46% smaller), at the fiducial config. `science_weight=100.0` is the
    RECOMMENDED setting for new work (same status as `apply_correction=True`/
    `warm_start_predictor="growth_scaled"` elsewhere in this project); default `1.0` preserves
    existing behavior exactly for every caller that does not opt in.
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

    row_weight = onp.where(kmag_fit <= k_science, science_weight, 1.0)
    sqrt_w = onp.sqrt(row_weight)
    c12, *_ = onp.linalg.lstsq(design_c0pinned * sqrt_w[:, None], target_c0pinned * sqrt_w,
                               rcond=None)
    return float(1.0), float(c12[0]), float(c12[1])


def screened_split_kernels(shape, boxsize, dx, mu, dtype_num=64):
    """(G_long_hat, G_short_hat) for the SCREENED kernel, built lambda_disc-consistently: the long
    channel's Green's function is defined from the SAME discrete Laplacian symbol the short-range
    relaxation's own steady state actually delivers (lambda_disc, not the continuum -k^2), so the
    two channels telescope against each other rather than against a continuum target neither one
    matches exactly. G_short_hat = -1/(mu^2 - lambda_disc) is EXACTLY hyperbolic.step's screened
    (mu > 0) steady state (verified algebraically and empirically -- RESULTS.md "B3"/"lambda_disc
    fix"). Residual mismatch after this fix is dominated by a SEPARATE, independent gradient-order
    inconsistency (short_range_acceleration's local gradient vs the order-4 spectral gradient used
    for the long channel) -- not corrected here, since DESIGN.md mandates a local gradient for the
    short-range channel specifically; see RESULTS.md for the quantified residual.
    """
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S_disc = mu ** 2 / (mu ** 2 - lam)
    return G_hat_disc * S_disc, G_hat_disc * (1.0 - S_disc)


def D1_symbol(kv, dx):
    """Exact Fourier symbol of `operators.gradient`'s central-difference stencil,
    (f[i+1]-f[i-1])/(2 dx): i*sin(k dx)/dx. THE production choice for the long channel's gradient
    (see `long_range_force_matched`), replacing the earlier order-4 spectral gradient.

    Why: a "gradient-matched vs true-spectral-reference" decomposition (RESULTS.md, "eleventh
    session") found that giving the long channel this SAME symbol the short channel's local
    relaxation already implements exactly reduces the split's own internal-consistency error from
    4.9% (lambda_disc alone) to 1.1e-4, and REMOVES the anisotropy (axis-aligned vs diagonal error
    is now indistinguishable at every k) -- confirming the gradient-symbol mismatch, not
    lambda_disc, was the dominant error term. A further decomposition against a fully-matched
    (lambda_disc + D1_symbol) monolithic reference showed the SPLIT contributes ~0 additional
    error beyond this (1-r ~ 1e-8-1e-10, P_ratio error 0.037% at every k -- the completeness
    floor). The remaining, much larger gap against DISCO-DJ's own spectral-gradient reference is a
    separate, bounded, standard FD-vs-spectral-gradient discretization systematic every
    FD-gradient PM code carries, not a defect in this split.
    """
    return 1j * jnp.sin(kv * dx) / dx


def long_range_force_matched(delta, boxsize, dx, mu, pos, res, n_part_tot, dtype_num=64, worder=2):
    """Long-range force for the screened, lambda_disc+D1-matched split (PRODUCTION DEFAULT as of
    RESULTS.md's "eleventh session" -- supersedes `long_range_force_screened`'s order-4 spectral
    gradient). Uses D1_symbol (matching `short_range_acceleration`'s own local gradient exactly)
    instead of an order-4 spectral gradient, so the long and short channels are symbolically
    identical, not just algebraically complementary -- this is what drives completeness from 4.9%
    down to the relaxation-convergence floor (1.1e-4) and removes the split's own anisotropy.
    """
    G_long_hat, _ = screened_split_kernels(delta.shape, boxsize, dx, mu, dtype_num=dtype_num)
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fphi = G_long_hat * jnp.fft.rfftn(delta)
    grids = [-jnp.fft.irfftn(D1_symbol(kv, dx) * fphi, s=shape) for kv in k_vecs]
    return jnp.stack([
        gather(grids[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(len(k_vecs))
    ], axis=-1)


def assert_momentum_conserved(A, tol=1e-10, label=""):
    """Standing test (RESULTS.md's "eleventh session", step 3): the mean force over all particles
    must vanish (translation invariance / momentum conservation) in a periodic box. This is what
    caught Fix 2A's (staggered-gradient) defect -- its mean force was ~1e-5 x RMS, not exact, while
    every symmetric-operator force checked here (D1, lambda_disc+D1) is exact to ~1e-17-1e-18.
    Call this on any newly-introduced force computation before trusting its dynamics.

    :raises AssertionError: if |mean(A)| / RMS(A) >= tol
    """
    mean_A = jnp.mean(A, axis=0)
    rms_A = jnp.sqrt(jnp.mean(A ** 2))
    ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    assert ratio < tol, (f"momentum not conserved{' (' + label + ')' if label else ''}: "
                        f"|mean(A)|/RMS(A) = {ratio:.3e} >= tol {tol:.3e}")
    return ratio


def short_range_acceleration(phi_short, pos, dx, boxsize, res, dtype_num=64, worder=2):
    """Short-range force: local central-difference gradient of phi_short, CIC-gathered at pos.

    Identical in spirit to `forcesplit.hyperbolic_acceleration` -- deliberately a LOCAL gradient,
    not FFT/spectral, per the design's local-force mandate for this channel.
    """
    dim = phi_short.ndim
    n_part_tot = pos.shape[0]
    acc_grid = [-gradient(phi_short, dx, axis=ax) for ax in range(dim)]
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


def default_n_sub(dx, rs, r_cut_factor=4.5):
    """Substep count for the short-range relaxation to converge a kernel of support r_cut =
    r_cut_factor * rs: N_sub ~ sqrt(3) * r_cut / dx (the CFL-stable substep's own propagation
    speed is dx/deta = sqrt(3) cs, independent of cs, so this count is cs-independent)."""
    r_cut = r_cut_factor * rs
    return int(round(3.0 ** 0.5 * r_cut / dx))


def default_tau(cs, rs):
    """Default short-range channel damping: critical damping at the smoothing wavenumber 1/rs."""
    return hyperbolic.critical_damping(cs, 1.0 / rs)
