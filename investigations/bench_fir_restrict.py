"""Microbenchmark: does `jax.lax.conv_general_dilated` beat the dense-circulant-matmul
`_apply_fir_1d` (hyppm/attic/telescoped_long_channel.py) for the WIDE windowed-sinc restriction/
prolongation kernel specifically (this session's #1 architectural experiment)?

Context: the telescoped long-range channel was found 3-4x SLOWER than a fine-mesh FFT at every
resolution tested, root-caused to `_apply_fir_1d`'s O(n^2)-per-line dense matmul (not exploiting
the kernel's compact support). A native conv primitive was tried and abandoned at the time
("blocked by a cuDNN environment issue" on Sherlock). This session's OWN `bench_laplacian_
stencil.py` already showed `jax.lax.conv_general_dilated` runs fine on THIS (NERSC) node -- but
LOST to the dense/concatenate approach for a TINY 3x3x3 stencil (3.2x slower), where a native
conv primitive's own dispatch overhead dominates. The windowed-sinc kernel here is a WIDE
(33-49-tap) 1D kernel -- a different regime where that overhead should be amortized over far more
FLOPs/invocation. Test directly rather than assume either way.

Three implementations of the SAME periodic 1D FIR convolution along one axis of a 3D array:
  1. matmul  -- the current, O(n^2)-per-line dense circulant matrix (`_apply_fir_1d`, unmodified,
               imported directly from the attic module).
  2. conv    -- `jax.lax.conv_general_dilated`, treating the other two axes as batch dims,
               circularly padding for periodicity.
  3. fft     -- for reference/context only (NOT a candidate -- an FFT-based convolution would
               defeat the entire "avoid an FFT for the coarse-mesh channel" cost-saving point this
               module exists for), included just to see how much headroom exists.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm.attic.telescoped_long_channel import windowed_sinc_kernel, _apply_fir_1d


def apply_fir_1d_conv(field, kernel, axis):
    """Periodic 1D convolution along `axis` via `jax.lax.conv_general_dilated` -- circularly pads
    by the kernel's own half-width, then a VALID convolution, treating the OTHER two axes as batch
    dims (moved to the front) and the target axis as the single spatial dim."""
    half = kernel.shape[0] // 2
    field_m = jnp.moveaxis(field, axis, -1)   # (..., n)
    orig_shape = field_m.shape
    n = orig_shape[-1]
    flat = field_m.reshape(-1, n)              # (batch, n)
    padded = jnp.concatenate([flat[:, -half:], flat, flat[:, :half]], axis=1)  # circular pad
    # conv_general_dilated wants (N, C, spatial...); treat batch as N, C=1
    x = padded[:, None, :]                     # (batch, 1, n+2*half)
    w = kernel[None, None, :]                  # (out_c=1, in_c=1, kernel_width)
    out = jax.lax.conv_general_dilated(x, w, window_strides=(1,), padding="VALID",
                                       dimension_numbers=("NCH", "OIH", "NCH"))
    out = out[:, 0, :]                         # (batch, n)
    out = out.reshape(orig_shape)
    return jnp.moveaxis(out, -1, axis)


def apply_fir_1d_fft(field, kernel, axis):
    """Reference only -- FFT-based circular convolution (not a real candidate, see module
    docstring)."""
    n = field.shape[axis]
    half = kernel.shape[0] // 2
    kfull = jnp.zeros(n, dtype=kernel.dtype)
    idx = (jnp.arange(-half, half + 1)) % n
    kfull = kfull.at[idx].set(kernel)
    fk = jnp.fft.rfft(kfull)
    ffield = jnp.fft.rfft(field, axis=axis)
    shape = [1] * field.ndim
    shape[axis] = fk.shape[0]
    out = jnp.fft.irfft(ffield * fk.reshape(shape), n=n, axis=axis)
    return out


def bench(name, fn, field, kernel, n_reps=20):
    out = fn(field, kernel, 0)
    for ax in range(1, field.ndim):
        out = fn(out, kernel, ax)
    jax.block_until_ready(out)   # warm-up

    t0 = time.time()
    for _ in range(n_reps):
        out = fn(field, kernel, 0)
        for ax in range(1, field.ndim):
            out = fn(out, kernel, ax)
    jax.block_until_ready(out)
    dt = (time.time() - t0) / n_reps
    print(f"{name:>10}: {dt*1000:.2f} ms/call (3D separable, {n_reps} reps)  "
         f"checksum={float(jnp.sum(out)):.6f}")
    return dt


def main():
    rng = onp.random.default_rng(0)
    for n in [192, 512]:
        for half_width in [16, 24]:
            print(f"\n=== n={n}  half_width={half_width} ({2*half_width+1} taps) ===")
            field = jnp.asarray(rng.normal(size=(n, n, n)))
            kernel = windowed_sinc_kernel(4.0, half_width)

            t_matmul = bench("matmul", _apply_fir_1d, field, kernel)
            t_conv = bench("conv", apply_fir_1d_conv, field, kernel)
            t_fft = bench("fft(ref)", apply_fir_1d_fft, field, kernel)

            print(f"conv vs matmul: {t_matmul/t_conv:.2f}x  |  fft(ref) vs matmul: {t_matmul/t_fft:.2f}x")


if __name__ == "__main__":
    main()
