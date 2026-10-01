"""PHASE_INFERENCE.md P2.1: `b_i` enter the composite linearly (`d_g = sum_i b_i * d_i`), so at
EVERY likelihood evaluation the optimal `b_i` (for the current trial `s`) can be solved for
analytically via weighted least squares, rather than sampled/optimized as free parameters -- "a
large practical advantage over HOD-based pipelines" per PHASE_INFERENCE.md sec2. The general
MATH here (b_i enter linearly -> lstsq) is already this project's own established practice for
the forward-only validation pipeline (`heft_h3_fit.py`'s own `onp.linalg.lstsq`/`solve` calls) --
but those are plain numpy, not differentiable, and built for a per-k-bin FORWARD fit, not a
per-likelihood-evaluation profiling step inside a differentiable chain. This is the new,
DIFFERENTIABLE version needed for that: solves the weighted normal equations with `jnp.linalg.
solve` (differentiable w.r.t. both the design matrix and the target, so gradients correctly flow
back through the profiled b_i to `s`), operating directly on the deposited per-operator fields
`heft_operators_jax.advect_operators_jax` already produces.
"""
import jax.numpy as jnp

from hyppm.inference.heft_operators_jax import OPERATOR_NAMES


def profile_bias_and_loglik(deposited, d_data, inv_var):
    """`deposited`: dict of (res,res,res) fields, one per OPERATOR_NAMES entry (the design
    matrix's own columns, flattened). `d_data`: (res,res,res) target field. `inv_var`: either a
    scalar or a (res,res,res) field of per-voxel inverse noise variance (real-space Gaussian
    likelihood convention, matching `heft_diff_forward.make_loglik`'s own).

    Returns (b_hat, loglik_profiled): `b_hat` the analytically-profiled bias vector (len(
    OPERATOR_NAMES),), and the log-likelihood AT that profiled b_hat (i.e. the actual quantity a
    MAP/HMC run would use -- gradients w.r.t. any input to `deposited`/`d_data` flow correctly
    back through this whole solve, not just through a FIXED b_hat)."""
    n_op = len(OPERATOR_NAMES)
    X = jnp.stack([deposited[name].reshape(-1) for name in OPERATOR_NAMES], axis=-1)  # (n_vox, n_op)
    y = d_data.reshape(-1)
    w = inv_var if jnp.ndim(inv_var) == 0 else inv_var.reshape(-1)

    Xw = X * w if jnp.ndim(inv_var) == 0 else X * w[:, None]
    AtA = Xw.T @ X          # (n_op, n_op) weighted normal-equations matrix
    Atb = Xw.T @ y          # (n_op,)
    b_hat = jnp.linalg.solve(AtA, Atb)

    d_g = X @ b_hat
    resid = d_g - y
    if jnp.ndim(inv_var) == 0:
        loglik = -0.5 * jnp.sum(inv_var * resid ** 2)
    else:
        loglik = -0.5 * jnp.sum(w * resid ** 2)
    return b_hat, loglik
