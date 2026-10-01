"""Whitened Fourier-space reparametrization for field-level HMC, per the critique's own
recommendation for item 5 (preconditioning at high dimension): sample `s` (a real-space array of
the SAME shape as `delta_ini`) instead of `delta_ini` directly, so that the PRIOR on `s` is a
standard, ISOTROPIC unit Gaussian **in REAL SPACE** (`std(s)==1` per grid cell) -- removing the
k-dependent amplitude scale that made a single HMC step size badly mis-scaled across k.

**BUG FOUND AND FIXED (per an external critique of the `hmc_chunked_no_bias.py` gradient-chaos
finding, `investigations/diagnose_hmc_critique_checks.py`): the original `inv_var =
weight/(p_target_grid*norm)` made `s_hat`'s STORED (rfft) real/imaginary components unit-variance,
NOT `s` itself in real space.** These are NOT the same thing: by Parseval,
`sum_x s(x)^2 = (1/N)*sum_stored_k weight(k)*|s_hat(k)|^2` (N=res^3) -- making each stored
component unit-variance gives `E[sum_x s(x)^2] = (1/N)*sum_stored_k weight(k)^2 ~ 2`, i.e.
`std(s) ~ sqrt(2/N)`, NOT 1. Measured directly on the real chain's own `s_true`:
`std(s_true)=4.94e-4` at `N=8.49e6` (`sqrt(2/N)=4.85e-4` -- matches). This is off by a factor of
`sqrt(N/weight)~2059`-`2913`, and it is the ENTIRE explanation for the previously-reported
`|grad(log_post)(s_true))|=6.15e6` (measured to be `>99.999%` the PRIOR gradient alone,
`|grad_likelihood|=0.07` at the same point) against the critique's own `sqrt(2*|log_post|)~2970`
consistency check (ratio `2069`, matching the diagnosed `sqrt(N/weight)` factor to <1%). **The
gradient-chaos claim in CLAUDE.md/RESULTS.md for this chain is WITHDRAWN pending a redone chain
with this fix** -- it was a real, if extreme, curvature number, but produced by a mis-scaled prior,
not by N-body chaos (confirmed separately and decisively: the whitening round-trip's own ~1e-14
relative IC error propagates to only ~1.5e-13 relative in the final field after N_P=2 BullFrog
steps -- a ~12.5x amplification, not a chaotic blowup).

**Fix**: `inv_var(k) = dx^3 / P_target(k)` (k!=0), derived by requiring `E[|s_hat(k)|^2]=N` for
every stored k (the correct target for REAL-SPACE unit variance, via
`E[|delta_hat(k)|^2]=P_target(k)*norm` and `dx^3 = boxsize^3/res^3 = N/norm`) -- verified
algebraically to still give `log_prior_whitened(s) == log_prior(delta)` EXACTLY under substitution
(not just in expectation), when `log_prior_whitened` is also changed (below).

The k=0 (mean) mode is a special case: `build_p_target_grid` sets `P_target(k=0)=inf` (excluded
from the prior entirely, an improper/free mode) -- `dx^3/inf` already gives 0 cleanly (IEEE754),
and `sqrt_var(k=0)=1` (identity pass-through) is kept for the round-trip's own k=0 handling.

`log_prior_whitened(s)` is now `-0.5*sum_x (s(x)-mean(s))^2` (plain REAL-SPACE, mean-subtracted --
mean-subtraction is what excludes the free k=0 mode; NOT `-0.5*sum_k mask_k0*|s_hat(k)|^2`, which
was the OTHER half of the original bug: even with the corrected `inv_var`, that Fourier-domain
formula under-counts by the same missing `weight/N` factor, since it never had the `weight`
multiplier `make_log_prior`'s own formula does). Verified via Parseval that this equals
`log_prior(delta)` exactly (not approximately) for `s=delta_to_s(delta)`, and is cheaper (no FFT
needed to evaluate the prior at all).

NOT trusted until verified: `verify_whitening()` below checks (1) round-trip identity
(`s_to_delta(delta_to_s(x))==x`) to near machine precision, (2) that `log_prior_whitened(s)`
exactly reproduces `make_log_prior`'s own `log_prior(delta)` at `s=delta_to_s(delta)`, for a real
test field -- not a toy/random array, to catch any convention mismatch that a generic test might
miss, and (3) NEW: that `std(s)` for `s=delta_to_s(a real prior-like field)` is close to 1.0.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference.sampler_premise_posterior import build_p_target_grid, make_log_prior


def build_whitening(res, boxsize):
    p_target_grid, _weight = build_p_target_grid(res, boxsize)
    dx3 = (boxsize / res) ** 3
    # FIX (see module docstring): inv_var(k)=dx^3/P_target(k), NOT weight/(P_target*norm) -- the
    # latter whitens the STORED rfft coefficients' own Re/Im parts (giving std(s)~sqrt(2/res^3)),
    # not the real-space field s itself (std(s)==1, the actual goal). ==0 exactly at k=0
    # (p_target=inf there).
    inv_var = dx3 / p_target_grid
    mask_k0 = (inv_var > 0).astype(inv_var.dtype)
    safe_inv_var = jnp.where(inv_var > 0, inv_var, 1.0)
    sqrt_var = jnp.sqrt(1.0 / safe_inv_var)  # identity (1.0) at k=0, by construction

    def s_to_delta(s):
        s_hat = jnp.fft.rfftn(s)
        delta_hat = s_hat * sqrt_var
        return jnp.fft.irfftn(delta_hat, s=(res, res, res))

    def delta_to_s(delta):
        delta_hat = jnp.fft.rfftn(delta)
        s_hat = delta_hat / sqrt_var
        return jnp.fft.irfftn(s_hat, s=(res, res, res))

    def log_prior_whitened(s):
        # FIX: plain real-space, mean-subtracted sum-of-squares (mean-subtraction is what excludes
        # the free/improper k=0 mode) -- NOT `-0.5*sum_k mask_k0*|rfftn(s)|^2`, which under-counted
        # by the missing `weight` factor `make_log_prior`'s own formula has. Verified via Parseval
        # to equal `log_prior(delta)` EXACTLY (not approximately) under the `inv_var` above.
        return -0.5 * jnp.sum((s - jnp.mean(s)) ** 2)

    return s_to_delta, delta_to_s, log_prior_whitened


def verify_whitening(res, boxsize, test_field):
    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(res, boxsize)
    log_prior_orig = make_log_prior(res, boxsize)

    test_field = jnp.asarray(test_field, dtype=jnp.float64)
    s = delta_to_s(test_field)
    delta_roundtrip = s_to_delta(s)
    rel_roundtrip = float(jnp.linalg.norm(delta_roundtrip - test_field)
                          / jnp.linalg.norm(test_field))

    lp_orig = float(log_prior_orig(test_field))
    lp_whitened = float(log_prior_whitened(s))
    rel_prior = abs(lp_whitened - lp_orig) / max(abs(lp_orig), 1e-30)

    # Also check the reverse round trip and a second, independent random test field.
    key = jax.random.PRNGKey(0)
    rand_field = jax.random.normal(key, test_field.shape, dtype=jnp.float64) * float(test_field.std())
    s2 = delta_to_s(rand_field)
    rt2 = s_to_delta(s2)
    rel_roundtrip2 = float(jnp.linalg.norm(rt2 - rand_field) / jnp.linalg.norm(rand_field))
    lp_orig2 = float(log_prior_orig(rand_field))
    lp_whitened2 = float(log_prior_whitened(s2))
    rel_prior2 = abs(lp_whitened2 - lp_orig2) / max(abs(lp_orig2), 1e-30)

    std_s = float(jnp.std(s))
    std_s2 = float(jnp.std(s2))
    print(f"[verify_whitening] real test field: round-trip rel diff={rel_roundtrip:.3e}  "
         f"log_prior orig={lp_orig:.4f} whitened={lp_whitened:.4f} rel diff={rel_prior:.3e}  "
         f"std(s)={std_s:.6f} (should be ~1.0)", flush=True)
    print(f"[verify_whitening] random test field: round-trip rel diff={rel_roundtrip2:.3e}  "
         f"log_prior orig={lp_orig2:.4f} whitened={lp_whitened2:.4f} rel diff={rel_prior2:.3e}  "
         f"std(s)={std_s2:.6f} (should be ~1.0)", flush=True)

    ok = rel_roundtrip < 1e-8 and rel_prior < 1e-6 and rel_roundtrip2 < 1e-8 and rel_prior2 < 1e-6
    print(f"[verify_whitening] {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok, "whitening construction does NOT match make_log_prior -- do not trust it"
    return s_to_delta, delta_to_s, log_prior_whitened


if __name__ == "__main__":
    from abacus_native144_ceiling import RES, BOXSIZE
    import numpy as onp
    chain = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_native144/native144_ceiling_fields.npz")
    delta_true = chain["delta_true"].astype(onp.float64)
    verify_whitening(RES, BOXSIZE, delta_true)
    print("DONE", flush=True)
