"""Task A sec 1.3-1.4: band-split Poisson solve for 2LPT's two ingredients (phi1 from delta_ini,
phi2 from S2), reusing `hyppm.kernelsplit`'s ALREADY-VALIDATED complementary Green's-function
split (`screened_split_kernels`: G_long_hat + G_short_hat = G_hat_disc identically, to
machine precision -- the same identity `tests/test_b2_kernelsplit_completeness.py` checks for the
FORCE kernel) applied here to the POISSON Green's function directly (source=delta_ini or S2)
instead of the dynamics' force kernel.

Why `screened_split_kernels` (not the Gaussian `green_split_kernels`): it is built consistently
against `lambda_disc` (the discrete 7-point Laplacian's own symbol, matching
`hyppm.operators.apply_laplacian` exactly) rather than the continuum `-k^2` -- CLAUDE.md's own
"eleventh session" finding that matching the DISCRETE operator, not the continuum one, is what
makes a split's own internal completeness reach ~1e-16 rather than a percent-level residual
(the D1_symbol fix). `G_short_hat` is EXACTLY `hyperbolic.step`'s own `mu>0` steady state, so the
short/local channel here is what a genuine finite-substep relaxation (G4+, not yet built) will
actually converge to, not an approximation of it.

Scope at THIS stage (G1-G3): BOTH channels solved via FFT on the full box -- no chunking, no
finite-substep relaxation yet (mirrors `kernelsplit.py`'s own `test_b2` completeness gate, which
is a static algebraic identity check with no time evolution). This isolates "is the SPLIT
correct" from "does a finite/chunked local relaxation converge to it" (G4, deferred).

S2 uses LOCAL (real-space, compact-stencil) finite differences matching `operators.apply_laplacian`/
`gradient` exactly (sec 1.4): per-axis second differences D_ii sum EXACTLY to
`operators.apply_laplacian` (free, exact -- G1), and mixed terms D_ij use the product of two
centred first differences (the SAME stencil `operators.gradient` already uses, i.e. matching the
production D1_symbol convention -- sec 1.4's own "match the pair, don't improve one member").

Known, not-yet-corrected limitation carried forward from the round-10 dealiasing-check finding:
this real-space pointwise product of second derivatives is computed with NO 3/2-rule dealiasing
(a genuinely local computation has no local analogue of that global zero-padding operation) --
`local_2lpt_dealiasing_check.py` measured this costs ~6.4% (not sub-percent) at k<0.1 for the
SPECTRAL-derivative version, so it is expected to also matter here; G2 measures and decomposes it
for THIS (local-derivative) construction directly rather than assuming the spectral number
transfers. Building the local dealiasing cascade (upsample via local interpolation kernel, form
product, restrict back -- the sec-4.2-style local_restrict/prolongate machinery run in the
upsampling direction) is explicitly deferred, not attempted here.
"""
import numpy as onp
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.kernelsplit import screened_split_kernels
from hyppm.operators import apply_laplacian, gradient

__all__ = ["band_split_poisson", "monolithic_poisson_disc", "local_S2", "local_2lpt"]


def monolithic_poisson_disc(source, boxsize, dx):
    """Exact FFT solve of the DISCRETE (lambda_disc-consistent) Poisson equation
    lambda_disc(k) * phi_hat(k) = source_hat(k), zero mode set to zero. This is the reference
    G3 compares the band split against -- deliberately the DISCRETE-operator solve, not the
    continuum -k^2 one (matching `screened_split_kernels`'s own G_hat_disc = 1/lambda_disc)."""
    from hyppm.kernelsplit import lambda_disc
    shape = source.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, dx)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    fsource = jnp.fft.rfftn(source)
    return jnp.fft.irfftn(G_hat_disc * fsource, s=shape)


def band_split_poisson(source, boxsize, dx, mu_split):
    """source: real (res,res,res) array (delta_ini or S2). Returns (phi_long, phi_short), each
    solved EXACTLY via FFT: phi_long + phi_short == monolithic_poisson_disc(source, ...) to
    machine precision (G3) -- NOT yet chunk-local; a future G4 replaces phi_short's own FFT solve
    with a genuine finite-substep `hyperbolic.step` relaxation (legitimate specifically because
    G_short_hat is a SCREENED/Yukawa Green's function -- compact-support-like real-space decay
    ~exp(-mu_split r)/r, unlike the unscreened 1/r kernel sec 1.3 warns cannot be relaxed locally).

    :param mu_split: screening wavenumber (1/length) -- the "k_split" scale mirroring kernelsplit's
        own `mu`/`rs` hyperparameter. Larger mu_split -> shorter screening length -> more of the
        signal lands in the long/global channel (needs a finer coarse mesh) but the short channel
        becomes more genuinely local (smaller buffer suffices). G3 sweeps this to confirm the
        SPLIT's own completeness is insensitive to the choice (as it must be, by construction).
    """
    shape = source.shape
    G_long_hat, G_short_hat = screened_split_kernels(shape, boxsize, dx, mu_split)
    fsource = jnp.fft.rfftn(source)
    phi_long = jnp.fft.irfftn(G_long_hat * fsource, s=shape)
    phi_short = jnp.fft.irfftn(G_short_hat * fsource, s=shape)
    return phi_long, phi_short


def local_S2(phi1, dx):
    """S2 = sum_{i<j} [phi1_,ii*phi1_,jj - (phi1_,ij)^2], via LOCAL finite differences (sec 1.2's
    literal equation (2), applied directly to the scalar potential phi1 -- equivalent to, but
    simpler than, DISCO-DJ's own psi_1-based route, `local_2lpt._MU2_TERMS`, since that route's
    signs/indices were already confirmed here to reduce to exactly this formula).

    D_ii (per axis) is the 3-point central second difference -- `sum_i D_ii(phi) ==
    apply_laplacian(phi, dx)` EXACTLY (G1). D_ij (i!=j) is the product of two applications of
    `operators.gradient` (the SAME centred first-difference stencil the production force channel
    already uses, D1_symbol-consistent) -- per sec 1.4, do not reach for a higher-order/spectral
    mixed derivative here without also upgrading D_ii to match (that mismatch is exactly what made
    the force worse in the eighteenth-session DRP-gradient episode).
    """
    def d_ii(axis):
        return (jnp.roll(phi1, -1, axis=axis) + jnp.roll(phi1, 1, axis=axis) - 2.0 * phi1) / dx ** 2

    def d_ij(ax_i, ax_j):
        return gradient(gradient(phi1, dx, axis=ax_j), dx, axis=ax_i)

    dxx = [d_ii(ax) for ax in range(3)]
    S2 = jnp.zeros_like(phi1)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        S2 = S2 + dxx[i] * dxx[j] - d_ij(i, j) ** 2
    return S2


def local_2lpt(delta_ini, boxsize, mu_split, s2_correction=False, phi2_gain=None):
    """Full local-2LPT pipeline: band-split Poisson solve for phi1 (source=delta_ini), local S2
    from phi1's own local second derivatives, band-split Poisson solve for phi2 (source=S2), local
    gradient (matching `operators.gradient`/D1_symbol) for the final displacements.

    Returns (psi_1, psi_2_ex), each (res,res,res,3) -- same output contract as
    `local_2lpt.fft_2lpt`, so the two are directly comparable mode-for-mode (G2).

    Both Poisson solves are STILL via FFT at this stage (band_split_poisson's own current scope,
    mirroring kernelsplit.py's long channel) -- the deliverable here is validating the SPLIT and
    the LOCAL S2 discretization, not yet chunk-locality (G4+).

    :param s2_correction: RETIRED, kept only for the record of a decisive NEGATIVE result -- if
        True, builds S2 from `phi1_tilde = phi1 - (dx**2/12)*delta_ini` instead of `phi1` directly
        (an INPUT-side correction, applied BEFORE the quadratic S2 product). Measured directly
        (`local_2lpt_gates.run_g2_s2_correction_check`): this makes BOTH `1-r` (4.8e-3 -> 1.6e-2,
        ~3.3x worse at k<0.1) AND `P_ratio` (+1.4% -> -15.2% at k<0.1, growing to +30% by Nyquist,
        an overshoot in the OPPOSITE direction at high k) WORSE, not better. Mechanism, understood
        after the fact: `phi1_tilde_hat = phi1_hat*(1-(dx^2/12)*lambda_disc)` IS an exact, real,
        k-diagonal gain on phi1 -- but S2 is a REAL-SPACE PRODUCT of phi1's own second derivatives,
        i.e. a CONVOLUTION in Fourier space, so reweighting phi1 before that nonlinear step changes
        the convolution's own mode-mixing structure, not just a per-output-mode gain on S2's own
        spectrum -- exactly the mechanism (aliasing/mode-mixing, not a diagonal transfer function)
        that also explains why `1-r` does not collapse under direction-binning (see RESULTS.md).
        Do not use; superseded by `phi2_gain`, which is applied on the OUTPUT side and is
        mathematically guaranteed not to change `1-r` (see below).
    :param phi2_gain: optional (c1, c2) tuple for an OUTPUT-side correction,
        `phi2_corrected = phi2 + c1*S2 + c2*apply_laplacian(S2,dx)` (c0 pinned at 1, mirroring
        `kernelsplit.refit_composite_ratio`'s own structure exactly, retargeted at phi2/S2 instead
        of phi/delta_res). Because `S2_hat = lambda_disc*phi2_hat` EXACTLY (our Poisson solve is
        exact, not a relaxed-limit approximation, per G3), this is EXACTLY `phi2_hat *
        (1 + c1*lambda_disc + c2*lambda_disc^2)` in Fourier space -- a real, k-diagonal
        multiplicative gain on the OUTPUT, which provably leaves `1-r` UNCHANGED (a real per-mode
        rescaling cannot change a correlation coefficient) and can only shift `P_ratio`. Use
        `fit_phi2_gain` to obtain (c1, c2) from measured data before passing this.
    """
    shape = delta_ini.shape
    res = shape[0]
    dx = boxsize / res

    phi1_long, phi1_short = band_split_poisson(delta_ini, boxsize, dx, mu_split)
    phi1 = phi1_long + phi1_short
    psi_1 = jnp.stack([-gradient(phi1, dx, axis=ax) for ax in range(3)], axis=-1)

    phi1_for_s2 = phi1 - (dx ** 2 / 12.0) * delta_ini if s2_correction else phi1
    S2 = local_S2(phi1_for_s2, dx)

    phi2_long, phi2_short = band_split_poisson(S2, boxsize, dx, mu_split)
    phi2 = phi2_long + phi2_short
    if phi2_gain is not None:
        c1, c2 = phi2_gain
        phi2 = phi2 + c1 * S2 + c2 * apply_laplacian(S2, dx)
    psi_2_ex = jnp.stack([gradient(phi2, dx, axis=ax) for ax in range(3)], axis=-1)

    return psi_1, psi_2_ex


def fit_phi2_gain(delta_ini, boxsize, mu_split, dealiased_psi2, k_fit_max, n_bins=20,
                  k_lo=None, k_hi=None):
    """Least-squares fit of `phi2_gain=(c1,c2)` for `local_2lpt`'s OUTPUT-side correction
    (`phi2 + c1*S2 + c2*apply_laplacian(S2,dx)`), c0 pinned at 1, mirroring
    `kernelsplit.refit_composite_ratio`'s own structure exactly. Target is the MEASURED (not
    analytically-derived) shell-averaged gain `g(k) = 1/sqrt(1+P_ratio_m1(k))` needed to bring the
    UNCORRECTED local psi_2_ex's magnitude spectrum up/down to match `dealiased_psi2`'s own,
    fit against `lambda_disc` (shell-mean) and `lambda_disc^2` -- an empirical fit, not the
    theoretical small-u Taylor form, since the measured ratio includes whatever the real
    discretization actually does (aliasing-fold contamination included, per the direction-binned
    finding that 1-r's own floor here is NOT a smooth transfer function -- this fit only targets
    the smooth GAIN/amplitude part, `P_ratio`, which IS well-defined and fittable regardless).

    :param delta_ini: the same IC delta used to build dealiased_psi2
    :param dealiased_psi2: `fft_2lpt(delta_ini, boxsize, aliased=False)`'s own psi_2_ex (target)
    :param k_fit_max: fit range, e.g. k_Nyq/2 (this project's own reporting convention)
    :param k_lo, k_hi: if given, BLEND the target toward 1.0 (no correction) above `k_lo`,
        smoothstep-complete by `k_hi` -- mirrors `kernelsplit.refit_composite_ratio`'s own
        `k_lo=0.18, k_hi=0.35` blend, built for exactly the same reason: an unconstrained fit over
        the WHOLE range trades away accuracy in the tight k<0.1 band for a marginally better
        aggregate fit (measured directly for THIS correction too, not just assumed to transfer --
        the uniform fit over k<=k_Nyq/2 regressed k<0.1's own P_ratio from +1.36% to +2.55%; see
        RESULTS.md). If None (default), no blend -- the ORIGINAL uniform-target behavior.
    :return: (c1, c2)
    """
    from hyppm.kernelsplit import lambda_disc
    shape = delta_ini.shape
    res = shape[0]
    dx = boxsize / res

    _, psi2_uncorrected = local_2lpt(delta_ini, boxsize, mu_split)
    mag_dealiased = onp.asarray(jnp.linalg.norm(dealiased_psi2, axis=-1))
    mag_uncorrected = onp.asarray(jnp.linalg.norm(psi2_uncorrected, axis=-1))
    f_dealiased = onp.fft.rfftn(mag_dealiased)
    f_uncorrected = onp.fft.rfftn(mag_uncorrected)
    P_dealiased = onp.abs(f_dealiased) ** 2
    P_uncorrected = onp.abs(f_uncorrected) ** 2

    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kx, ky, kz = (onp.asarray(k) for k in onp.broadcast_arrays(*k_vecs))
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    lam_full = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], dx))

    def blend_weight(k):
        if k_lo is None:
            return onp.zeros_like(k)
        t = onp.clip((k - k_lo) / (k_hi - k_lo), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    edges = onp.linspace(1e-6, k_fit_max, n_bins + 1)
    lam_bins, target_bins = [], []
    for b in range(n_bins):
        m = (kmag >= edges[b]) & (kmag < edges[b + 1])
        if m.sum() == 0:
            continue
        Pd = P_dealiased[m].mean()
        Pu = P_uncorrected[m].mean()
        if Pd <= 0 or Pu <= 0:
            continue
        g_measured = 1.0 / onp.sqrt(Pu / Pd)
        k_mean = float(kmag[m].mean())
        w = float(blend_weight(onp.asarray(k_mean)))
        g = (1.0 - w) * g_measured + w * 1.0
        lam_bins.append(lam_full[m].mean())
        target_bins.append(g - 1.0)

    lam_bins = onp.asarray(lam_bins)
    target_bins = onp.asarray(target_bins)
    design = onp.stack([lam_bins, lam_bins ** 2], axis=-1)
    c12, *_ = onp.linalg.lstsq(design, target_bins, rcond=None)
    return float(c12[0]), float(c12[1])
