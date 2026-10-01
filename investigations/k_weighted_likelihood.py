"""Fourier-diagonal, information-consistent likelihood + analytic mass matrix, replacing the
i.i.d.-per-voxel real-space Gaussian likelihood that (per a direct domain-expert critique of the
first WF-warmstart chain, ATLAS_WIENER_WARMSTART.md sec 12) over-constrains every k-mode equally
regardless of how much genuine information the data actually carries about it.

Key empirical finding this is built on (measured directly, `hmc_1gpc_diagnose_model_error.py`):
`sigma_model = RMS(forward(delta_true) - d) ~ 1e-13` -- i.e. ZERO, since `d` was built as EXACTLY
`forward(delta_true)` with no injected noise in this experiment. So the ~100%-of-RMS residual the
old chain plateaued at is NOT irreducible forward-model error (the model CAN represent `d`
exactly, at delta_ini=delta_true) -- it reflects that the CHAIN had not found delta_true, which is
hard because of genuine, PHYSICAL k-dependent information loss: nonlinear structure formation
mixes k-modes, so `d`'s own k-mode at k does NOT, in general, correlate with `delta_true`'s SAME
k-mode beyond what pure mode-coupling allows. This is measured directly (also
`hmc_1gpc_diagnose_model_error.py`): r_raw(k) = corr(d, delta_true) (full field, no WF at all)
starts at 0.98 (k~0.037) and crosses zero near k~0.5, going slightly negative beyond -- an
UNBEATABLE ceiling for the WF (which is a purely linear, phase-preserving rescaling per k-mode, so
its own r(k) is mathematically forced to equal r_raw(k) exactly -- confirmed, not a WF bug) but
NOT necessarily unbeatable for the full nonlinear HMC, which can exploit cross-k mode-coupling
(the very-well-constrained low-k modes, r~0.98, feed information about high-k structure through
the forward model's own nonlinear physics) -- something no k-diagonal method, WF or this new
likelihood alike, can capture either, but which full-field HMC gradients still can.

Derivation of P_err(k) and the mass matrix, from ALREADY-MEASURED quantities only (no new
dynamics): treating `d_hat(k) = gain*delta_ini_hat(k) + n_hat(k)` with `n` uncorrelated with
delta_ini at each k (the same assumption behind r(k)=sqrt(gain(k)) for a textbook Wiener filter,
now inverted to solve for the EFFECTIVE noise given the MEASURED r instead of an assumed one):

    r(k)^2 = gain^2*S(k) / (gain^2*S(k) + P_err(k))
    =>  P_err(k) = gain^2 * S(k) * (1 - r(k)^2) / r(k)^2

In the SAME whitened/unit-prior-variance basis `fisher_mass_matrix_lib.py` already uses (mass_hat
= 1 + Fisher(k), Fisher(k) = gain^2*S(k)/P_err(k) at linear order), this collapses to a remarkably
clean, closed form:

    Fisher(k) = gain^2*S(k) / P_err(k) = r(k)^2 / (1 - r(k)^2)
    mass_hat(k) = 1 + Fisher(k) = 1 / (1 - r(k)^2)

-- i.e. the mass matrix can be read DIRECTLY off the measured r(k) curve, no expensive
finite-difference Fisher calibration needed (though `verify_mass_matrix_analytic` below spot-
checks this against a real finite-difference measurement before it is trusted -- this project's
own standing "verify before trusting" practice).

The likelihood itself uses the FULL (RES_LOCAL)^3 field, NOT core-masked: `r(k)`/`S(k)` were both
measured on the full field, and Fourier-transforming a hard-masked (core-only, zero-padded)
residual would introduce real, well-documented tophat-crop leakage (this project's own standing
rule) that a full-field transform avoids entirely.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid


def build_q_grid_from_r(k_centers, r_vals, n_modes, res, boxsize, q_floor=1e-3, q_ceiling=0.9999):
    """Interpolates q(k)=1-r(k)^2 (measured, shell-binned) onto the full rfft grid, in log(q) vs
    log(k) (matches `fisher_mass_matrix_lib.build_mass_hat`'s own log-log convention -- q(k) is
    monotonically increasing from ~0.03 at the lowest measured k to ~1 at high k over the range
    actually measured here, well-suited to log-log interpolation, unlike r(k) itself which
    changes sign and cannot be log-interpolated directly). Flat-extrapolated beyond the measured
    k range (same convention as build_mass_hat). Clipped to [q_floor, q_ceiling] throughout --
    q=0 would give an infinite mass_hat (a mode with LITERALLY zero information budget beyond
    what's plausible from a finite, noisy measurement of r); q=1 would give a zero Fisher
    contribution (fine on its own) but is clipped anyway for symmetry/robustness.
    """
    valid = (n_modes > 0) & onp.isfinite(r_vals)
    k_valid = onp.asarray(k_centers)[valid]
    q_valid = onp.clip(1.0 - onp.asarray(r_vals)[valid] ** 2, q_floor, q_ceiling)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    log_k_clipped = onp.log(onp.clip(kmag, k_valid[0], k_valid[-1]))
    log_q_grid = onp.interp(log_k_clipped, onp.log(k_valid), onp.log(q_valid))
    q_grid = onp.where(kmag > 0, onp.exp(log_q_grid), 1.0)  # k=0: q=1 -> Fisher contribution 0
    return onp.clip(q_grid, q_floor, q_ceiling)


def build_mass_hat_from_q(q_grid):
    """mass_hat(k) = 1/(1-Fisher) ... see module docstring: mass_hat = 1/q(k)."""
    return jnp.asarray(1.0 / q_grid)


def build_inv_var_err_from_q(q_grid, S_grid, gain, res, boxsize):
    """inv_var_err(k), in the SAME role/units as `sampler_premise_posterior.make_log_prior`'s own
    `inv_var` -- i.e. `log_likelihood(s) = -0.5*sum_k inv_var_err(k)*|resid_hat(k)|^2` for
    `resid_hat = rfftn(forward(...) - d)` on the FULL field. Derived as
    `inv_var_err = weight_mult/(P_err*norm)`, `P_err = gain^2*S(k)*q(k)/(1-q(k))` -- reformulated
    to compute `(1-q)/q` directly rather than forming `P_err` (which -> infinity as q -> 1, i.e.
    exactly where the weight should vanish) as an intermediate, avoiding any risk of an
    overflow/NaN at high k where the data has essentially no linear information (q~1).
    """
    norm = res ** 6 / boxsize ** 3
    weight = onp.full(q_grid.shape, 2.0)
    weight[..., 0] = 1.0
    weight[..., -1] = 1.0
    S = onp.where(onp.isfinite(onp.asarray(S_grid)), onp.asarray(S_grid), 0.0)
    with onp.errstate(divide="ignore", invalid="ignore"):
        inv_var_err = weight * (1.0 - q_grid) / onp.where(q_grid > 0, q_grid, 1.0) \
            / onp.where((gain ** 2 * S) > 0, gain ** 2 * S, onp.inf) / norm
    inv_var_err = onp.where(onp.isfinite(inv_var_err), inv_var_err, 0.0)
    return jnp.asarray(inv_var_err)


def make_log_likelihood_k_weighted(inv_var_err_grid, res, forward, bare_delta_to_gp_gm,
                                   s_to_delta, delta_final_obs):
    """Full-field (NOT core-masked -- see module docstring on Fourier leakage), Fourier-diagonal
    Gaussian likelihood: -0.5*sum_k inv_var_err(k)*|resid_hat(k)|^2, resid = forward(...) - d."""
    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = delta_final - delta_final_obs
        resid_hat = jnp.fft.rfftn(resid)
        return -0.5 * jnp.sum(inv_var_err_grid * jnp.abs(resid_hat) ** 2)
    return log_likelihood


def verify_mass_matrix_analytic(log_likelihood, s_true, res, dx, q_grid, k_centers_check,
                                boxsize, eps_fd=1e-3, cache_path=None):
    """Spot-check the analytic mass_hat=1/q(k) against a REAL finite-difference Fisher
    measurement at a few k values, under THIS (new, k-weighted) likelihood -- per this project's
    own standing 'verify before trusting' practice. Reuses `fisher_mass_matrix_lib.
    measure_fisher_diagonal`'s own diagonal-probe machinery (avoids the axis-aligned central-
    difference null at k_Nyq that an axis-aligned probe would hit)."""
    from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal

    k_probe, fisher_measured = measure_fisher_diagonal(log_likelihood, s_true, res, dx,
                                                       n_k=len(k_centers_check), eps_fd=eps_fd,
                                                       cache_path=cache_path)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    print(f"{'k':>8} {'Fisher (finite-diff)':>22} {'Fisher (analytic 1/q-1)':>24} {'ratio':>8}",
         flush=True)
    for i, k_val in enumerate(k_probe):
        idx = int(onp.argmin(onp.abs(kmag - k_val)))
        q_here = q_grid.flat[idx]
        fisher_analytic = 1.0 / q_here - 1.0
        ratio = fisher_measured[i] / fisher_analytic if fisher_analytic > 0 else float("nan")
        print(f"{k_val:>8.4f} {fisher_measured[i]:>22.4e} {fisher_analytic:>24.4e} {ratio:>8.3f}",
             flush=True)
    return k_probe, fisher_measured
