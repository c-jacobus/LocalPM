"""Idea #8 (this session's own numbering): does replacing the telescoped long-range channel's
WIDE windowed-sinc restriction/prolongation kernel (`hyppm/attic/telescoped_long_channel.py`,
2*half_width+1 = 33-49 taps) with a NARROW, fixed-width particle-mesh mass-assignment kernel --
TSC (quadratic B-spline, 3 taps) or PCS (cubic B-spline, 4 taps) -- finally make the coarse-mesh
long channel faster than the fine-mesh-FFT alternative (`kernelsplit.long_range_force_matched`)
it was built to replace, without breaking momentum conservation or costing more accuracy than
this project is willing to accept?

Everything below is a DUPLICATE of `hyppm/attic/telescoped_long_channel.py`'s relevant functions
(never edited in place, per this project's standing convention), generalized in one respect: the
original `_circulant_matrix`/`_apply_fir_1d`/`local_restrict`/`prolongate` implicitly assume an
ODD-length kernel symmetric about offset 0 (so convolution is trivially self-adjoint, and
`prolongate` can reuse the exact same convolution call as `local_restrict`). TSC (3 taps, offsets
-1,0,1) satisfies this and is a literal drop-in. PCS (4 taps) does NOT: an even-length FIR filter's
own transpose is a one-sample-shifted copy of itself (a standard "Type-II linear-phase filter"
fact -- see `pcs_kernel_1d`'s docstring), so reusing `local_restrict`'s exact convolution for
`prolongate` would NOT be the true adjoint. `_fir_conv_1d_general` below takes an explicit
(kernel, offsets) pair and a `transpose` flag that negates the offsets, which is verified below
(`check_adjoint`) to make `local_restrict_general`/`prolongate_general` exact adjoints of each
other for windowed-sinc (regression, should reproduce ~1e-16 as the original module already
established), TSC, and PCS alike -- not assumed, checked.

`band_kernel_hat` is copied verbatim (kernel-family-independent). `long_range_force_telescoped_general`
is the same physics as `long_range_force_telescoped`, generalized to select a kernel family.
"""
import jax
import jax.numpy as jnp

from discodj.core.scatter_and_gather import gather
from discodj.core.grids import get_fourier_grid

from hyppm.kernelsplit import lambda_disc, D1_symbol

__all__ = [
    "windowed_sinc_kernel", "tsc_kernel_1d", "pcs_kernel_1d",
    "local_restrict_general", "prolongate_general", "check_adjoint",
    "band_kernel_hat", "long_range_force_telescoped_general",
    "local_restrict_matmul_general", "prolongate_matmul_general",
]


# ---------------------------------------------------------------------------
# Kernel families
# ---------------------------------------------------------------------------

def _hann_window(n):
    """Verbatim copy of the attic module's own helper."""
    if n == 1:
        return jnp.ones(1)
    idx = jnp.arange(n)
    return 0.5 - 0.5 * jnp.cos(2 * jnp.pi * idx / (n - 1))


def windowed_sinc_kernel(factor, half_width):
    """Verbatim copy of `attic.telescoped_long_channel.windowed_sinc_kernel` -- the PRODUCTION
    baseline this session is trying to beat on cost without giving up too much accuracy. Kept here
    (not imported) per this project's duplicate-and-regression-check convention. Returns
    (kernel, offsets) to match the generalized calling convention below (offsets = -half..half).

    NOTE: `offsets` is deliberately a plain Python tuple of ints, not a jnp array -- it is used as
    a STATIC `jnp.roll` shift amount in `_fir_conv_1d_general`, which requires a concrete Python
    int even when the surrounding code is jax.jit-traced (a jnp array closed over from outside a
    jit boundary still becomes an abstract tracer once iterated/indexed INSIDE the traced function,
    so `int(tracer)` fails at trace time -- caught by the speed benchmark's own jax.jit wrapping,
    not assumed)."""
    x = jnp.arange(-half_width, half_width + 1)
    h = jnp.sinc(x / factor)
    window = _hann_window(2 * half_width + 1)
    h = h * window
    h = h / jnp.sum(h)
    return h, tuple(range(-half_width, half_width + 1))


def tsc_kernel_1d():
    """TSC (Triangular-Shaped Cloud, quadratic B-spline, order 2) mass-assignment kernel, Hockney &
    Eastwood's standard formula W(-1)=0.5*(0.5-s)^2, W(0)=0.75-s^2, W(+1)=0.5*(0.5+s)^2, evaluated
    at the fractional offset s=0 -- i.e. a particle sitting EXACTLY on a grid point, the natural,
    non-degenerate alignment for an even-order (odd-tap-count) B-spline (see module docstring: odd
    order/even tap-count splines like PCS instead need s=0.5 to avoid degenerating). At s=0:
    [1/8, 3/4, 1/8], offsets (-1, 0, 1) -- 3 taps, independent of any coarsening factor (unlike
    `windowed_sinc_kernel`, whose cutoff/support both scale with `factor`). Sums to 1 exactly
    (preserves the restricted field's mean). Odd length, symmetric about offset 0 -> trivially
    self-adjoint under circular convolution, exactly like `windowed_sinc_kernel`.
    """
    return jnp.array([1.0 / 8.0, 3.0 / 4.0, 1.0 / 8.0]), (-1, 0, 1)


def pcs_kernel_1d():
    """PCS (Piecewise Cubic Spline, order 3) mass-assignment kernel, Hockney & Eastwood's standard
    formula W(i-1)=(1-s)^3/6, W(i)=(4-6s^2+3s^3)/6, W(i+1)=(4-6(1-s)^2+3(1-s)^3)/6, W(i+2)=s^3/6,
    evaluated at s=0.5 -- the natural, most-symmetric fractional offset for an odd-order/4-tap
    spline (s=0 degenerates to only 3 nonzero taps, since the cubic B-spline sampled exactly at
    integers vanishes at its own +-2 support boundary; verified by direct substitution before
    picking s=0.5, not assumed). At s=0.5: [1/48, 23/48, 23/48, 1/48], offsets (-1, 0, 1, 2) -- 4
    taps, independent of any coarsening factor, sums to 1 exactly. UNLIKE the 3 kernels above, this
    is an EVEN-length kernel with offsets NOT symmetric about 0 (they straddle the point midway
    between offsets 0 and 1) -- its own circular-convolution operator is provably NOT self-adjoint
    (a "Type-II linear-phase filter": symmetric coefficients, but the transpose is a one-sample-
    shifted copy of the same filter, not the filter itself). `local_restrict_general`/
    `prolongate_general` handle this correctly via the explicit `transpose` flag on
    `_fir_conv_1d_general` (verified numerically by `check_adjoint`, not assumed from the odd-tap
    kernels' own simpler self-adjoint case).
    """
    return jnp.array([1.0 / 48.0, 23.0 / 48.0, 23.0 / 48.0, 1.0 / 48.0]), (-1, 0, 1, 2)


# ---------------------------------------------------------------------------
# General (kernel, offsets)-pair FIR machinery -- roll-based (cheap for few taps)
# ---------------------------------------------------------------------------

def _fir_conv_1d_general(field, kernel, offsets, axis, transpose=False):
    """Periodic 1D convolution with an explicit (kernel, offsets) pair, via jnp.roll shift-and-add:
    out[i] = sum_k kernel[k] * field[i + offsets[k]] (periodic) if not transpose, else
    out[i] = sum_k kernel[k] * field[i - offsets[k]] (the operator's exact algebraic adjoint under
    circular convolution -- verified by `check_adjoint`, derived by tracking how `_circulant_matrix`
    -- attic module -- transposes: mat.T's nonzero structure is exactly `kernel` at NEGATED
    offsets). For an odd-length kernel symmetric about offset 0 (windowed_sinc, TSC), transpose has
    no effect (negating a symmetric offset set reproduces the same set) -- these two calls are
    then identical, matching the attic module's own (justified, not just assumed) shortcut of
    reusing the same convolution for both `local_restrict` and `prolongate`. For PCS, they differ.
    """
    out = jnp.zeros_like(field)
    for k, o in zip(kernel, offsets):
        shift = -int(o) if not transpose else int(o)
        out = out + k * jnp.roll(field, shift, axis=axis)
    return out


def local_restrict_general(field, kernel, offsets, factor):
    """Generalized `local_restrict`: FIR-smooth (given kernel family) then subsample every
    `factor`-th point along each axis."""
    smoothed = field
    for axis in range(field.ndim):
        smoothed = _fir_conv_1d_general(smoothed, kernel, offsets, axis, transpose=False)
    return smoothed[::factor, ::factor, ::factor]


def prolongate_general(field_coarse, kernel, offsets, factor, shape_fine):
    """Generalized `prolongate`: zero-insert by `factor`, then apply the EXACT adjoint FIR
    (transpose=True) -- for windowed-sinc/TSC this equals `local_restrict_general`'s own
    convolution (self-adjoint); for PCS it uses the negated-offset version, which is what actually
    makes this the true transpose of `local_restrict_general` (checked, not assumed)."""
    upsampled = jnp.zeros(shape_fine, dtype=field_coarse.dtype)
    upsampled = upsampled.at[::factor, ::factor, ::factor].set(field_coarse)
    out = upsampled
    for axis in range(field_coarse.ndim):
        out = _fir_conv_1d_general(out, kernel, offsets, axis, transpose=True)
    return out


def check_adjoint(kernel, offsets, factor, shape_fine, seed=0, dtype=jnp.float64):
    """<local_restrict_general(x), y> vs <x, prolongate_general(y)> for random x (fine), y
    (coarse) -- must agree to floating-point precision if `local_restrict_general`/
    `prolongate_general` are exact adjoints. Returns the relative discrepancy."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(seed))
    x = jax.random.normal(key1, shape_fine, dtype=dtype)
    shape_coarse = tuple(s // factor for s in shape_fine)
    y = jax.random.normal(key2, shape_coarse, dtype=dtype)
    Rx = local_restrict_general(x, kernel, offsets, factor)
    Py = prolongate_general(y, kernel, offsets, factor, shape_fine)
    lhs = float(jnp.sum(Rx * y))
    rhs = float(jnp.sum(x * Py))
    return abs(lhs - rhs) / (abs(lhs) + abs(rhs) + 1e-300)


# ---------------------------------------------------------------------------
# General (kernel, offsets)-pair FIR machinery -- dense-matmul variant (for the roll-vs-matmul
# speed question at narrow tap counts; generalizes the attic module's own `_circulant_matrix`/
# `_apply_fir_1d`, which assumed offsets = -half..half)
# ---------------------------------------------------------------------------

def _circulant_matrix_general(kernel, offsets, n):
    row_idx = jnp.arange(n)[:, None]
    col_idx = (row_idx + jnp.asarray(offsets)[None, :]) % n
    mat = jnp.zeros((n, n), dtype=kernel.dtype)
    return mat.at[row_idx, col_idx].set(jnp.broadcast_to(kernel, (n, kernel.shape[0])))


def _apply_fir_1d_matmul_general(field, kernel, offsets, axis, transpose=False):
    n = field.shape[axis]
    mat = _circulant_matrix_general(kernel, offsets, n)
    field_m = jnp.moveaxis(field, axis, -1)
    out = field_m @ (mat if transpose else mat.T)
    return jnp.moveaxis(out, -1, axis)


def local_restrict_matmul_general(field, kernel, offsets, factor):
    smoothed = field
    for axis in range(field.ndim):
        smoothed = _apply_fir_1d_matmul_general(smoothed, kernel, offsets, axis, transpose=False)
    return smoothed[::factor, ::factor, ::factor]


def prolongate_matmul_general(field_coarse, kernel, offsets, factor, shape_fine):
    upsampled = jnp.zeros(shape_fine, dtype=field_coarse.dtype)
    upsampled = upsampled.at[::factor, ::factor, ::factor].set(field_coarse)
    out = upsampled
    for axis in range(field_coarse.ndim):
        out = _apply_fir_1d_matmul_general(out, kernel, offsets, axis, transpose=True)
    return out


# ---------------------------------------------------------------------------
# Physics: band Green's function + telescoped long-range force (kernel-family-generic)
# ---------------------------------------------------------------------------

def band_kernel_hat(shape, boxsize, dx, mu_hi, mu_lo, dtype_num=64):
    """Verbatim copy of `attic.telescoped_long_channel.band_kernel_hat` -- kernel-family
    independent, no changes needed."""
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, dx)
    q2 = -lam
    term_hi = jnp.where(q2 + mu_hi ** 2 > 1e-300, 1.0 / (q2 + mu_hi ** 2), 0.0)
    if mu_lo is None:
        term_lo = jnp.where(q2 > 1e-300, 1.0 / q2, 0.0)
    else:
        term_lo = jnp.where(q2 + mu_lo ** 2 > 1e-300, 1.0 / (q2 + mu_lo ** 2), 0.0)
    return term_hi - term_lo


_KERNEL_FAMILIES = {
    "tsc": lambda factor, half_width: tsc_kernel_1d(),
    "pcs": lambda factor, half_width: pcs_kernel_1d(),
    "sinc": lambda factor, half_width: windowed_sinc_kernel(factor, half_width),
}


def get_kernel_offsets(family, factor, half_width=24):
    return _KERNEL_FAMILIES[family](factor, half_width)


def long_range_force_telescoped_general(delta_fine, boxsize, mu_1, mu_0, factor_a, factor_b,
                                        pos, res_pm, n_part_tot, kernel_family="sinc",
                                        half_width=24, use_matmul=False, dtype_num=64, worder=2):
    """Same physics as `attic.telescoped_long_channel.long_range_force_telescoped` -- two
    telescoping bands, each solved on its own coarse mesh, fed by a cheap LOCAL restriction of the
    next-finer band's density and prolongated back (its restriction's exact adjoint) before
    gathering on the fine mesh -- generalized to select the restriction/prolongation kernel family
    (`kernel_family` in {"sinc","tsc","pcs"}) and implementation (`use_matmul`: dense circulant
    matmul vs jnp.roll shift-and-add).

    :param kernel_family: "sinc" (regression baseline, reproduces the attic module exactly at
        `half_width`), "tsc" (3 taps, factor-independent), "pcs" (4 taps, factor-independent)
    :param use_matmul: if True, use the dense-circulant-matrix implementation; if False (default),
        use the roll-based shift-and-add implementation -- see `bench_higher_order_mass_
        assignment.py` for which one actually wins at 3-4 taps on this hardware.
    """
    res_a = res_pm // factor_a
    res_b = res_a // factor_b
    dx_a = boxsize / res_a
    dx_b = boxsize / res_b
    shape_fine = (res_pm,) * delta_fine.ndim
    shape_a = (res_a,) * delta_fine.ndim
    ndim = delta_fine.ndim

    kernel, offsets = get_kernel_offsets(kernel_family, factor_a, half_width)
    kernel_b, offsets_b = get_kernel_offsets(kernel_family, factor_b, half_width)

    restrict = local_restrict_matmul_general if use_matmul else local_restrict_general
    prolong = prolongate_matmul_general if use_matmul else prolongate_general

    delta_a = restrict(delta_fine, kernel, offsets, factor_a)
    delta_b = restrict(delta_a, kernel_b, offsets_b, factor_b)

    G_a = band_kernel_hat(delta_a.shape, boxsize, dx_a, mu_1, mu_0, dtype_num=dtype_num)
    G_b = band_kernel_hat(delta_b.shape, boxsize, dx_b, mu_0, None, dtype_num=dtype_num)

    def force_grids(delta, G_hat, dx):
        k_vecs = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
        fphi = G_hat * jnp.fft.rfftn(delta)
        return [-jnp.fft.irfftn(D1_symbol(kv, dx) * fphi, s=delta.shape) for kv in k_vecs]

    def gather_fine(grids_fine):
        return jnp.stack([
            gather(g, pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                   dtype_num=dtype_num, worder=worder)
            for g in grids_fine
        ], axis=-1)

    grids_a = force_grids(delta_a, G_a, dx_a)
    grids_a_fine = [prolong(g, kernel, offsets, factor_a, shape_fine) * factor_a ** ndim
                    for g in grids_a]

    grids_b = force_grids(delta_b, G_b, dx_b)
    grids_b_a = [prolong(g, kernel_b, offsets_b, factor_b, shape_a) * factor_b ** ndim
                for g in grids_b]
    grids_b_fine = [prolong(g, kernel, offsets, factor_a, shape_fine) * factor_a ** ndim
                    for g in grids_b_a]

    A_a = gather_fine(grids_a_fine)
    A_b = gather_fine(grids_b_fine)
    return A_a + A_b
