"""PHASE_INFERENCE.md P2.1 (Fourier-space likelihood, "-2lnL = sum_k |d(k)-M(k;s,b,T)|^2/[P_n(k)
+1/n_bar]") + P2.3 (`T(k)` transfer nuisance, "a smooth T(k) with two or three parameters").

`T(k)` multiplies the model's own composite prediction per-k (`M(k) = T(k) * sum_i b_i*d_i(k)`),
parametrized `T(k;c) = 1 - c1*k^2 - c2*k^4` (matching P2.3's own literal injection test,
`T_inj(k)=1-c*k^2`, generalized to 2 parameters per PHASE_INFERENCE.md sec2's "two or three").
For FIXED c, `T(k;c)` is a known per-k rescaling, so the composite is still LINEAR in b_i (just
with a T-rescaled design matrix) -- b_i are still analytically profiled via the same weighted
normal equations as `heft_bias_profile.py`, just operating on rfft coefficients instead of
real-space voxels, and with each design column pre-multiplied by T(k) before profiling.

Noise model: a DECLARED (not yet measured) flat placeholder `P_n(k)=const` -- P2.1's own real,
measured `P_n(k)` (from this program's own Session 5 H5 work) is not yet wired in here; this is
explicitly a placeholder pending that, same status as `heft_diff_forward.py`'s own real-space
noise level.
"""
import jax.numpy as jnp

from hyppm.inference.heft_operators_jax import OPERATOR_NAMES


def transfer_T(k, c1, c2):
    return 1.0 - c1 * k ** 2 - c2 * k ** 4


def profile_bias_and_loglik_fourier(deposited, d_data, kmag, inv_var_k, c1, c2):
    """`deposited`/`d_data`: real-space (res,res,res) fields (rfft'd internally). `kmag`:
    (res,res,res//2+1) magnitude grid matching the rfft layout. `inv_var_k`: scalar or per-k-mode
    inverse noise variance (Fourier convention). `c1,c2`: T(k) nuisance parameters (fixed for
    this call -- profiled/optimized by the caller, e.g. via a grid or nested optimizer).

    Returns (b_hat, loglik) exactly as `heft_bias_profile.profile_bias_and_loglik`, but operating
    on RFFT coefficients with the T(k)-rescaled design matrix."""
    T_k = transfer_T(kmag, c1, c2)
    n_op = len(OPERATOR_NAMES)
    d_hat = jnp.stack([jnp.fft.rfftn(deposited[name]) for name in OPERATOR_NAMES], axis=-1)
    d_hat_T = d_hat * T_k[..., None]              # (res,res,res//2+1,n_op), T-rescaled columns
    y_hat = jnp.fft.rfftn(d_data)

    X = d_hat_T.reshape(-1, n_op)
    y = y_hat.reshape(-1)
    w = inv_var_k if jnp.ndim(inv_var_k) == 0 else inv_var_k.reshape(-1)

    # complex normal equations: solve Re(X^H W X) b = Re(X^H W y) treating b as real (bias
    # coefficients are physically real numbers multiplying a real-space field)
    Xw = X * w if jnp.ndim(inv_var_k) == 0 else X * w[:, None]
    AtA = jnp.real(jnp.conj(Xw).T @ X)
    Atb = jnp.real(jnp.conj(Xw).T @ y)
    b_hat = jnp.linalg.solve(AtA, Atb)

    model_hat = X @ b_hat.astype(X.dtype)
    resid = model_hat - y
    if jnp.ndim(inv_var_k) == 0:
        loglik = -0.5 * jnp.sum(inv_var_k * jnp.abs(resid) ** 2)
    else:
        loglik = -0.5 * jnp.sum(w * jnp.abs(resid) ** 2)
    return b_hat, loglik
