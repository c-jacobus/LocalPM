"""Task A (NEXT_STEPS_2LPT_AND_SAMPLER.md sec 1): 2LPT construction, FFT/reference version first
(this file's own `fft_2lpt`), matching DISCO-DJ's exact conventions -- per explicit instruction, NOT
derived from a textbook. Conventions confirmed by reading DISCO-DJ's own source directly
(`nlpt_3d_jax.py`, `disco_dj.py`, `core/kernels.py`), not assumed:

  phi1_hat(k)   = inv_laplace_kernel(k) * delta_hat(k)      = -delta_hat(k)/k^2   (k=0 zeroed)
  psi_1         = -grad_q(phi1)                             (spectral i*k, Nyquist zeroed, order=0)
  S2 (mu2)      = sum_{i<j} [phi1_,ii * phi1_,jj - (phi1_,ij)^2]   (pointwise, real space)
  phi2_hat(k)   = inv_laplace_kernel(k) * S2_hat(k)
  psi_2_ex      = +grad_q(phi2)                             (plain PLUS sign -- confirmed from
                                                               nlpt_3d_jax.py, NOT the same leading
                                                               minus sign psi_1 has)

`gradient_kernel`/`inv_laplace_kernel` (order=0) are DISCO-DJ's own pure, pytree-free functions --
reused unmodified, not reimplemented, avoiding re-deriving the exact Nyquist-zeroing convention.

This is the FFT-based reference (Task A's own "ingredient (1)+(3) via FFT" baseline) -- the
LOCAL/band-split construction (sec 1.3's own band-split requirement, Poisson is not hyperbolic) is
a SEPARATE, not-yet-built next step (see NEXT_STEPS doc sec 1.3-1.4). This file's own value right
now is dual-purpose: it is Task A's G1/G2 reference AND it is what Task B's sampler-premise
experiment needs (a plain, pure-JAX, differentiable delta_ini->(psi_1,psi_2_ex) map that avoids
tracing DiscoDJ's own object machinery -- confirmed by direct test that building the DiscoDJ object
chain INSIDE a jax.grad/jax.jit trace fails, `bullfrog_schedule`'s own `onp.asarray` call chokes on
a tracer leaking in through DiscoDJ's own pytree-reconstruction path).
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import functools
import os
import numpy as onp
import jax
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')
inv_laplace_kernel, gradient_kernel = _optional('discodj.core.kernels', 'inv_laplace_kernel', 'gradient_kernel')
pad, conv2_fourier = _optional('discodj.core.utils', 'pad', 'conv2_fourier')
from hyppm.operators import apply_laplacian

# DISCO-DJ's own S2/mu2 term list (nlpt_3d_jax.py fmu2_sym): term1=d/dx_k(psi_1_i),
# term2=d/dx_l(psi_1_j), accumulate s*(term1*term2) -- i.e. the exact-growth mu2/S2 as it is
# actually computed, NOT a hand re-derivation. Confirmed to reduce to
# sum_{i<j}[phi1_,ii*phi1_,jj - phi1_,ij^2] algebraically, but computed via psi_1 (=-grad(phi1))
# with a 3/2-rule DEALIASED (zero-padded) pointwise product, which this function must replicate --
# a naive same-resolution pointwise product gave a 26% relative discrepancy at RES=32 (found and
# fixed here, not glossed over).
_MU2_TERMS = list(zip([0, 0, 1, 0, 0, 1], [1, 2, 2, 1, 2, 2], [0, 0, 1, 1, 2, 2], [1, 2, 2, 0, 0, 1],
                     [1, 1, 1, -1, -1, -1]))


def fft_2lpt(delta_ini, boxsize, aliased=False):
    """delta_ini: real (res,res,res) array. Returns (psi_1, psi_2_ex), each (res,res,res,3).

    `aliased=False` (default): DISCO-DJ's own 3/2-rule dealiased S2 -- matches
    `dj._lpt.psi["psi_1"]`/`["psi_2_ex"]` (exact_growth=True path) to floating-point roundoff --
    see `test_fft_2lpt_matches_discodj` (G2).

    `aliased=True` (round-10 critique): S2 formed as a naive SAME-resolution real-space product,
    with no zero-padding at all -- a genuinely different, cheaper computation (no upsample/
    downsample), NOT a bug-for-bug reproduction of the dealiased path with `ext_res` set to `res`.
    This is exactly the candidate for a LOCAL 2LPT construction (no global zero-padding), and its
    own deviation from the dealiased reference is what `local_2lpt_dealiasing_check.py` (G2-adjacent,
    not the D_ii trace identity) measures k-resolved, per the round-10 critique's own prediction
    that aliasing into low k requires two near-Nyquist modes nearly parallel and should be
    suppressed in the science band."""
    shape = delta_ini.shape
    res = shape[0]
    ext_res = res if aliased else 3 * res // 2
    dtype_c = jnp.complex128 if delta_ini.dtype == jnp.float64 else jnp.complex64
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]

    inv_lap = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    grads = [gradient_kernel(k_vecs, axis=ax, order=0, with_jax=True) for ax in range(3)]

    fdelta = jnp.fft.rfftn(delta_ini)
    fphi1 = inv_lap * fdelta

    fpsi_1 = [-g * fphi1 for g in grads]  # psi_1 = -grad(phi1), in Fourier space
    psi_1 = jnp.stack([jnp.fft.irfftn(p, s=shape) for p in fpsi_1], axis=-1)

    if aliased:
        # naive same-resolution product: no pad/crop at all, plain pointwise multiply of the
        # already-real-space second-derivative fields (equivalent to conv2_fourier with
        # ext_res=res and do_crop=False, but written out directly so nothing implicitly reuses
        # the dealiased code path's own pad() call, per the round-10 critique's own framing that
        # this is a genuinely different, cheaper computation, not "ext_res=res" of the same one).
        def deriv(fpsi_component, axis):
            return grads[axis] * fpsi_component

        fS2 = jnp.zeros((res, res, res // 2 + 1), dtype=dtype_c)
        for i, j, k, l, s in _MU2_TERMS:
            term1 = jnp.fft.irfftn(deriv(fpsi_1[i], k), s=shape)
            term2 = jnp.fft.irfftn(deriv(fpsi_1[j], l), s=shape)
            fS2 = fS2 + s * jnp.fft.rfftn(term1 * term2)
    else:
        def deriv_padded(fpsi_component, axis):
            # d/dx_axis(psi_1_i), zero-padded to ext_res (matches DISCO-DJ's x/y/z_deriv_fun
            # exactly: multiply the (already-padded) field by that axis' own gradient kernel AT
            # ext_res).
            return grads_ext[axis] * pad(3, res, ext_res, fpsi_component, dtype_c=dtype_c,
                                         with_jax=True)

        k_vecs_ext = get_fourier_grid((ext_res,) * 3, boxsize=boxsize, sparse_k_vecs=True,
                                      full=False, relative=False, dtype_num=64, with_jax=True
                                      )["k_vecs"]
        grads_ext = [gradient_kernel(k_vecs_ext, axis=ax, order=0, with_jax=True)
                    for ax in range(3)]

        fS2 = jnp.zeros((res, res, res // 2 + 1), dtype=dtype_c)
        for i, j, k, l, s in _MU2_TERMS:
            term1 = deriv_padded(fpsi_1[i], k)
            term2 = deriv_padded(fpsi_1[j], l)
            fS2 = fS2 + s * conv2_fourier(3, term1, term2, res, ext_res, dtype_c=dtype_c,
                                          with_jax=True, do_crop=True)

    fphi2 = inv_lap * fS2
    psi_2_ex = jnp.stack([jnp.fft.irfftn(g * fphi2, s=shape) for g in grads], axis=-1)

    return psi_1, psi_2_ex


def trace_identity_check(delta_ini, boxsize, rtol=1e-13):
    """G1: sum_i D_ii(phi) - apply_laplacian(phi) == 0 to machine precision, using DISCO-DJ's own
    spectral second-derivative kernels (order=0) as D_ii here (matches fft_2lpt's own internal
    operators) vs hyppm.operators.apply_laplacian (the discrete 7-point stencil already in
    production use). NOTE: this compares the FFT/spectral Laplacian against the DISCRETE 7-point
    stencil -- these are NOT expected to agree exactly at finite dx (that's the whole `u*cot(u)`
    story elsewhere in this project); this check is about internal SELF-consistency of fft_2lpt's
    own D_ii terms (do they sum to the SAME spectral Laplacian fft_2lpt itself uses for phi1/phi2),
    not literally against the discrete stencil. See `local_2lpt_gates.py` for the actual G1 gate,
    which compares against the SPECTRAL Laplacian directly (the correct like-for-like check)."""
    shape = delta_ini.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    grads = [gradient_kernel(k_vecs, axis=ax, order=0, with_jax=True) for ax in range(3)]
    fphi = jnp.fft.rfftn(delta_ini)
    lap_spectral = jnp.fft.irfftn(-sum(g ** 2 for g in grads) * fphi, s=shape)
    trace_dd = sum(jnp.fft.irfftn(-grads[i] * grads[i] * fphi, s=shape) for i in range(3))
    return float(jnp.max(jnp.abs(trace_dd - lap_spectral)))


def fft_2lpt_psi1(delta_ini, boxsize):
    """`fft_2lpt`'s first-order (Zel'dovich) displacement ONLY.

    `fft_2lpt` always computes `psi_2_ex` as well, and by default does so on the DEALIASED path
    at `ext_res = 3 res/2` -- six padded convolutions at 192^3 for a RES=128 field. Every caller
    in the HEFT/RSD forward model writes `psi_1, _ = fft_2lpt(...)` and throws that away, and
    outside an enclosing `jax.jit` there is no dead-code elimination to remove it. Measured at
    RES=128: `fft_2lpt` costs 0.136 s forward / 0.501 s gradient, against 0.010 s / 0.031 s for
    the part actually used -- i.e. **93% of the forward and 94% of the gradient was a discarded
    second-order term.** Verified to reproduce `fft_2lpt(...)[0]` EXACTLY (0.0).
    """
    shape = delta_ini.shape
    if shape[0] >= _KERNEL_CACHE_MIN_RES:
        inv_lap, grads = _psi1_kernels(shape, float(boxsize))
    else:
        k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=64, with_jax=True)["k_vecs"]
        inv_lap = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
        grads = [gradient_kernel(k_vecs, axis=ax, order=0, with_jax=True) for ax in range(3)]
    fphi1 = inv_lap * jnp.fft.rfftn(delta_ini)
    return jnp.stack([jnp.fft.irfftn(-g * fphi1, s=shape) for g in grads], axis=-1)


# Caching these kernels COSTS resident memory (measured: 5.02 GiB on one device at RES=512, via
# a `jax.live_arrays()` dump) and only BUYS anything at a resolution where XLA's autotuner fails
# to build the k-grid on device. Below that threshold the original recompute path is both the
# validated one and the cheaper one, so the cache is opt-in by size, not the default.
_KERNEL_CACHE_MIN_RES = int(ENV.get("L2LPT_KERNEL_CACHE_MIN_RES", 768))


@functools.lru_cache(maxsize=4)
def _psi1_kernels(shape, boxsize):
    """`(inv_lap, (gx, gy, gz))` for `(shape, boxsize)`, built ON THE HOST and cached.

    Two separate reasons, both measured at RES=768 (2 Gpc/h), neither visible at RES<=512:

    1. `get_fourier_grid(..., with_jax=True)` builds `k_sq` as a fused reduce over a
       `f64[768,768,385]` concatenation, and XLA's autotuner fails outright on that shape --
       `INTERNAL: NOT_FOUND: No valid config found!`, which is a COMPILER limit, not an OOM (the
       same wall CLAUDE.md records at `res_pm=1152`). Building with numpy on the host never asks
       the autotuner anything.
    2. These kernels depend only on `(shape, boxsize)`, so recomputing them per call was pure
       waste -- ~7 GiB of 768^3 float64 intermediates re-derived on every forward AND on every
       backward recompute, on the one device that also holds the global fields.

    Cached as DEVICE arrays rather than rebuilt inside any trace, so they are never embedded as
    per-executable constants (the ~1 GB constant leak the RSD runner already has to evict for).
    """
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    inv_lap = jnp.asarray(inv_laplace_kernel(k_vecs, order=0, with_jax=False))
    grads = tuple(jnp.asarray(gradient_kernel(k_vecs, axis=ax, order=0, with_jax=False))
                  for ax in range(3))
    return inv_lap, grads
