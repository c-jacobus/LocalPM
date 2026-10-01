"""JAX port of `heft_operators.build_operators`, needed because PHASE_INFERENCE.md's P1
(end-to-end gradient validation) requires differentiating through the bias-operator
construction, and the original (`heft_operators.py:24`) is pure numpy. Mechanical port only --
same FFT-based invariant construction, no algorithmic changes. Verified against the original to
machine precision on a random field (`heft_p1_verify_operators_jax.py`) before being trusted in
any gradient chain.
"""
import jax.numpy as jnp


def _fourier_grid_jax(res, boxsize, dtype=None):
    """`dtype` defaults to float64 -- the historical behaviour -- and exists only so a float32
    caller does not get silently promoted back to float64 by multiplying against this grid.
    That promotion is easy to miss: it leaves the DERIVED operators (`O_s2`, `O_lap`, which are
    built from `k2`) in float64 while the directly-filtered ones come out float32."""
    d = boxsize / res
    kx = (2 * jnp.pi * jnp.fft.fftfreq(res, d=d))[:, None, None]
    ky = (2 * jnp.pi * jnp.fft.fftfreq(res, d=d))[None, :, None]
    kz = (2 * jnp.pi * jnp.fft.rfftfreq(res, d=d))[None, None, :]
    if dtype is not None:
        kx, ky, kz = kx.astype(dtype), ky.astype(dtype), kz.astype(dtype)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    return kx, ky, kz, k2


def build_operators_jax(delta_L, boxsize, lam, dtype=None):
    """Exact JAX mirror of `heft_operators.build_operators` -- same signature, same return dict
    (mask_frac returned as a 0-d jnp array -- see the note at the return statement; it was a
    plain Python float until a `jax.jit` incompatibility forced the change, since it is a
    diagnostic, not part of any differentiated loss).

    `dtype` is PURELY ADDITIVE and defaults to `float64`, which is the historical, unconditional
    behaviour -- every existing caller is byte-for-byte unaffected. It exists because this
    function returns SEVEN mesh-sized fields, and at RES=512 that is 7 GiB in float64 inside an
    otherwise-float32 model: an HLO probe of the full gradient found `f64[512,512,512]` as one of
    its most numerous buffers even though nothing downstream needs that precision. Passing
    `dtype=jnp.float32` halves it. Gated in `tests/test_t_precision.py` against the float64 path.
    """
    res = delta_L.shape[0]
    dtype = jnp.float64 if dtype is None else dtype
    delta_L = delta_L.astype(dtype)
    kx, ky, kz, k2 = _fourier_grid_jax(res, boxsize, dtype=dtype)
    kmag = jnp.sqrt(k2)
    k2_safe = jnp.where(k2 == 0.0, 1.0, k2)

    dL_k = jnp.fft.rfftn(delta_L)
    # The MASK is always decided in float64, whatever `dtype` the arithmetic runs in.
    # `kmag <= lam` is a knife-edge comparison, and this project's own configurations routinely
    # put whole shells of modes EXACTLY on `lam` (at res=48 / box=200, `lam` is exactly 12 k_F).
    # Deciding it in float32 then flips entire modes in or out of the operator basis, which is an
    # O(1) error on those modes, not roundoff: measured 4.5e-2 RMS on `O_delta` -- a plain sharp-k
    # filter -- against 3.5e-7 at a config whose modes miss the boundary. Computing the mask in
    # float64 costs one boolean grid and removes the whole failure mode.
    _, _, _, k2_64 = _fourier_grid_jax(res, boxsize)
    mask = (jnp.sqrt(k2_64) <= lam)
    dLf_k = dL_k * mask
    delta_Lf = jnp.fft.irfftn(dLf_k, s=(res, res, res))

    kvec = [kx, ky, kz]
    D = {}
    for i in range(3):
        for j in range(i, 3):
            D[(i, j)] = jnp.fft.irfftn((kvec[i] * kvec[j] / k2_safe) * dLf_k, s=(res, res, res))

    I1 = delta_Lf
    I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2
        + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2
        + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
    s2 = (2.0 / 3.0) * I1 ** 2 - 2.0 * I2

    O_lap = jnp.fft.irfftn(-k2 * dLf_k, s=(res, res, res))

    O_1 = jnp.ones_like(delta_Lf)
    O_delta = delta_Lf
    O_delta2 = delta_Lf ** 2 - jnp.mean(delta_Lf ** 2)
    O_s2 = s2 - jnp.mean(s2)

    return dict(O_1=O_1, O_delta=O_delta, O_delta2=O_delta2, O_s2=O_s2, O_lap=O_lap,
               delta_Lf=delta_Lf, mask_frac=jnp.mean(mask))
    # `mask_frac` is returned as a 0-d ARRAY, not a Python float. It is a pure diagnostic (the only
    # consumer, `heft_p1_verify_operators_jax.py`, formats it with `:.6f`, which works identically
    # for a 0-d array), and the `float()` it used to carry was a CONCRETE-VALUE READ that made this
    # whole function -- and therefore the entire differentiable forward model -- impossible to wrap
    # in `jax.jit`. Un-jitted, a single RES=16 gradient costs 3-15s; jitted it is milliseconds, so
    # this one cast was blocking every jit-dependent diagnostic in this track. Verified a no-op:
    # every returned operator field and the full `make_forward` output are bit-identical to a
    # golden reference captured before the change.


OPERATOR_NAMES = ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")


def advect_operators_jax(ops, psi, q, boxsize, res_analysis, worder=3, batch_size=None):
    """Differentiable mirror of `heft_operators.advect_operators` -- IDENTICAL computation, only
    difference is the final `out[name] = onp.asarray(mesh)` cast is dropped (that cast is what
    blocks gradients from flowing back through `psi`/`ops` in the original). `discodj.core.
    scatter_and_gather.scatter` is `custom_vjp`-differentiable already (this project's own
    established convention elsewhere), so this needed no other change."""
    from discodj.core.scatter_and_gather import scatter
    res_op = q.shape[0]
    n_part = res_op ** 3
    pos = (q + psi).reshape(-1, 3)
    if batch_size is None:
        batch_size = n_part
    pos_j = jnp.asarray(pos, dtype=jnp.float64)
    out = {}
    for name in OPERATOR_NAMES:
        w_flat = jnp.asarray(ops[name].reshape(-1, 1), dtype=jnp.float64)
        mesh = jnp.zeros((res_analysis,) * 3, dtype=jnp.float64)
        for lo in range(0, n_part, batch_size):
            hi = min(lo + batch_size, n_part)
            mesh = scatter(mesh, pos_j[lo:hi], hi - lo, res_analysis, boxsize, dtype_num=64,
                          worder=worder, weight=w_flat[lo:hi])
        out[name] = mesh
    return out
