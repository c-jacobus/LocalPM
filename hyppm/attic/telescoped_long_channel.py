"""SUPERSEDED (RESULTS.md, "fifteenth session") -- coarse-mesh telescoped long-range channel for
the range-based force split (`kernelsplit.py`).

WHAT THIS WAS FOR: making `kernelsplit`'s long-range channel genuinely local/cheap (a coarse mesh
+ telescoping bands instead of a fine-mesh FFT every step) -- the original Trial 2 cost goal. Built
and validated across the thirteenth session: a Hann-windowed sinc FIR restriction operator matches
the exact FFT-restriction ceiling in field-level accuracy; `prolongate` (its exact linear-algebra
adjoint) fixes a real, measured ~1e-4 momentum-conservation defect that a naive direct-coarse-mesh
gather has; the resulting `long_range_force_telescoped` is momentum-exact to machine precision and
was validated in a real 6-step BullFrog dynamical run. The actual bottleneck found was
IMPLEMENTATION cost, not correctness: the FIR convolution (`_apply_fir_1d`, a dense circulant
matmul) is O(n^2) per mesh line, not O(n*kernel_width) -- it doesn't exploit the kernel's compact
support the way a proper sparse/native convolution primitive would, and the resulting
`run_kernelsplit_telescoped` measured SLOWER than the existing fine-mesh-FFT path at every
resolution tested (96/192/384), with the gap widening, not narrowing, at larger N.

WHY IT WAS SUPERSEDED: a fourteenth-session strategic reset found that at `cs=c` (instead of this
project's usual `cs << c`), the hyperbolic solver's own retardation error is negligible everywhere
above the box fundamental -- eliminating the need for ANY force split (`driver.run_no_split`),
which reproduces a matched-operator monolithic elliptic solve to `1-r~2e-7`, better than this split
ever achieved, with none of the machinery in this module.

WHY IT MIGHT BE WANTED BACK: the fifteenth session separated two claims that had been travelling
together under "causal locality" -- Claim A (nearest-neighbor/temporal-blocking parallelism, ghost
exchange every w substeps) is validated at cs=c via the two-chunk causality test. Claim B (memory
retirement / domain decomposition over cosmological durations, needing the causal domain of
dependence per step to be MUCH smaller than the box) is DEAD at cs=c -- an N_sub scan found a hard
CFL wall (no graceful degradation, straight to NaN below the CFL floor), and the implied required
ghost width `cs*eta_BullFrogStep` is comparable to or larger than the box itself at cs=c, not
reducible via warm-starting. If Claim B is ever revisited, it needs `cs << c` for the box-scale
field -- exactly the regime this module's long channel was built for. The windowed-sinc
restriction and adjoint-consistent prolongation developed here are genuinely the right tool for
THAT problem, not a wrong turn; they are kept here rather than deleted for exactly that reason.

Original module docstring context (from `kernelsplit.py`, unchanged): this is the coarse-mesh
optimization of the range-based force split's long-range channel, which itself splits the Green's
function by range (G_long + G_short = G identically for any density) rather than the density by
perturbative order -- see `kernelsplit.py` for that split's own still-valid module docstring.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import jax.numpy as jnp

gather = _optional('discodj.core.scatter_and_gather', 'gather')
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from ..kernelsplit import lambda_disc, D1_symbol

__all__ = [
    "windowed_sinc_kernel", "local_restrict", "prolongate", "band_kernel_hat",
    "long_range_force_telescoped",
]


def _hann_window(n):
    """Standard Hann window, `n` taps. numpy/jax has no built-in jnp.hanning; written out to avoid
    a dependency on a function that may not exist across jax versions."""
    if n == 1:
        return jnp.ones(1)
    idx = jnp.arange(n)
    return 0.5 - 0.5 * jnp.cos(2 * jnp.pi * idx / (n - 1))


def windowed_sinc_kernel(factor, half_width):
    """Hann-windowed sinc FIR filter, `2*half_width+1` taps, cutoff matched to a mesh coarsened by
    `factor`: a standard decimation anti-aliasing kernel. Normalized to unit sum (preserves the
    restricted field's mean exactly)."""
    x = jnp.arange(-half_width, half_width + 1)
    h = jnp.sinc(x / factor)
    window = _hann_window(2 * half_width + 1)
    h = h * window
    return h / jnp.sum(h)


def _circulant_matrix(kernel, n):
    """Dense (n,n) circulant matrix for periodic convolution with `kernel` along an axis of
    length n. Built once per (kernel, n) pair -- cheap (n<=192 here, so <=36864 entries)."""
    half = kernel.shape[0] // 2
    offsets = jnp.arange(-half, half + 1)
    row_idx = jnp.arange(n)[:, None]
    col_idx = (row_idx + offsets[None, :]) % n
    mat = jnp.zeros((n, n), dtype=kernel.dtype)
    return mat.at[row_idx, col_idx].set(jnp.broadcast_to(kernel, (n, kernel.shape[0])))


def _apply_fir_1d(field, kernel, axis):
    """Periodic 1D convolution with a compact-support kernel, along `axis` -- a strictly LOCAL
    stencil operation (no FFT), implemented as a dense circulant matmul rather than a Python loop
    of `jnp.roll` shift-and-adds: the naive per-tap loop was measured at ~13.6x slower for a
    49-tap kernel on a 192^3 array (RESULTS.md, "thirteenth session") -- XLA has no efficient
    native primitive for "many small elementwise rolls," but GEMM (always available, no cuDNN
    dependency) is extremely well-optimized on GPU, and a mesh axis is small enough (<=192 here)
    that a dense (n,n) circulant matrix is cheap to build and multiply. Exact to floating-point
    precision vs the naive version (verified to 2.7e-15). NOTE (fifteenth session): this dense
    matmul is O(n^2) per line, not O(n*kernel_width) -- it does NOT exploit the kernel's compact
    support, which is the actual reason the resulting force path measured slower than the
    fine-mesh FFT it was meant to replace. A real fix needs a genuinely sparse/banded
    implementation or a working `jax.lax.conv_general_dilated` (blocked by a cuDNN environment
    issue when this was tried).
    """
    n = field.shape[axis]
    mat = _circulant_matrix(kernel, n)
    field_m = jnp.moveaxis(field, axis, -1)
    out = field_m @ mat.T
    return jnp.moveaxis(out, -1, axis)


def local_restrict(field, factor, half_width):
    """Cheap, LOCAL (non-FFT) fine-to-coarse density restriction: a Hann-windowed sinc FIR
    anti-aliasing filter (compact support, applied via periodic convolution) followed by
    subsampling every `factor`-th point along each axis.

    Why this exists: a static aliasing budget (RESULTS.md, "thirteenth session") found that
    telescoping bands recombine exactly (1.1e-16) but a NAIVE per-band implementation --
    independently CIC-depositing particles at each band's own coarse resolution -- is WORSE than a
    single coarse mesh, because each independent deposit introduces its own uncorrelated aliasing
    noise that compounds across bands. Restricting the density LOCALLY from the next-finer mesh
    instead avoids this: at half_width ~ 16-24 fine cells (for a 4x coarsening factor), this
    operator matches the accuracy of an EXACT (fine-mesh FFT-truncation) restriction at every k
    tested -- unlike an under-designed iterated 3-tap binomial smoother (a candidate tried first;
    its non-adjustable Gaussian-like rolloff can't cleanly separate anti-aliasing from signal
    preservation and only partially helps).
    """
    kernel = windowed_sinc_kernel(factor, half_width)
    smoothed = field
    for axis in range(field.ndim):
        smoothed = _apply_fir_1d(smoothed, kernel, axis)
    return smoothed[::factor, ::factor, ::factor]


def prolongate(field_coarse, factor, half_width, shape_fine):
    """Exact adjoint of `local_restrict` (verified numerically to ~2e-16 for random test fields):
    zero-insert (upsample) by `factor` along each axis, then apply the SAME windowed-sinc kernel.
    `local_restrict`'s kernel is symmetric (h[i]=h[-i]), so a convolution's own transpose is the
    same convolution -- the only other piece of `local_restrict` (subsampling) has zero-insertion
    as its exact transpose. Used to fix the momentum-conservation defect found in
    `long_range_force_telescoped`: gathering a coarse-mesh force field directly (implicitly
    assuming a DIRECT CIC deposit at that coarse resolution) is not adjoint to a RESTRICTED
    density, which is what breaks exact momentum cancellation. Prolongating the force field back to
    the fine mesh (matching however many restriction steps built that band's density) before
    gathering there restores the adjoint pairing with the fine mesh's own CIC deposit, at which
    point the standard Newton's-third-law antisymmetry argument applies again exactly.
    """
    upsampled = jnp.zeros(shape_fine, dtype=field_coarse.dtype)
    upsampled = upsampled.at[::factor, ::factor, ::factor].set(field_coarse)
    kernel = windowed_sinc_kernel(factor, half_width)
    out = upsampled
    for axis in range(field_coarse.ndim):
        out = _apply_fir_1d(out, kernel, axis)
    return out


def band_kernel_hat(shape, boxsize, dx, mu_hi, mu_lo, dtype_num=64):
    """Potential Green's function for one telescoping band: 1/(q^2+mu_hi^2) - 1/(q^2+mu_lo^2),
    q^2 = -lambda_disc (this mesh's OWN discrete Laplacian symbol, matching `screened_split_kernels`'
    lambda_disc-consistency). `mu_lo=None` means the band extends down to the unscreened base
    (1/q^2, mu_lo->0). Sign convention matches `screened_split_kernels`' G_long_hat exactly: with
    mu_lo=None and mu_hi=mu, this reduces to the SAME single-band G_long_hat used in
    `long_range_force_matched` (verified algebraically and by the completeness check in
    `investigations/telescoping_bands_test.py`, to 1.1e-16). Two adjacent bands
    (mu_hi=mu_1,mu_lo=mu_0) and (mu_hi=mu_0,mu_lo=None) sum EXACTLY to the single band
    (mu_hi=mu_1,mu_lo=None) for any intermediate mu_0.
    """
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


def long_range_force_telescoped(delta_fine, boxsize, mu_1, mu_0, factor_a, factor_b, half_width,
                                pos, res_pm, n_part_tot, dtype_num=64, worder=2):
    """Coarse-mesh telescoped long-range force -- SUPERSEDED, see module docstring for why. Kept
    functional and tested (`tests/test_momentum_conservation.py::test_momentum_conserved_telescoped`)
    in case Claim B (memory retirement, needs cs<<c) is revisited.

    Band_A (mu_0 < mu < mu_1) solved on a mesh coarsened by `factor_a` from the fine force mesh;
    Band_B (mu < mu_0, the longest range) solved on a mesh further coarsened by `factor_b` from
    Band_A's own mesh. NO FFT ever runs on the fine (res_pm) mesh for this channel -- each band's
    own coarse density comes from a cheap LOCAL restriction (`local_restrict`) of the next-finer
    density, not an independent CIC deposit (shown to introduce fresh, compounding aliasing noise)
    and not a fine-mesh FFT (which would defeat the entire cost-saving point -- though see the
    module docstring: the cost-saving point was NOT achieved with this implementation).

    :param delta_fine: density contrast on the fine force mesh, shape (res_pm,)*dim
    :param mu_1: the short/long split boundary (same mu as `kernelsplit.long_range_force_matched`'s
        short channel is built to complement -- Band_A+Band_B must recombine to that SAME
        single-band G_long for the split's own completeness to hold)
    :param mu_0: the intermediate telescoping boundary between Band_A and Band_B (0 < mu_0 < mu_1)
    :param factor_a: coarsening factor from the fine mesh to Band_A's mesh
    :param factor_b: further coarsening factor from Band_A's mesh to Band_B's mesh
    :param half_width: windowed-sinc restriction/prolongation half-width (fine-mesh cells for the
        first restriction step; Band_A-mesh cells for the second) -- 16-24 was found sufficient at
        a 4x factor; wider stencils needed for larger per-step coarsening factors
    :return: A_long, shape (n_part_tot, dim)

    Momentum-conserving to machine precision (RESULTS.md, "thirteenth session" -- verified
    |mean(A)|/RMS(A) ~ 1e-17-3e-17 on both synthetic and real BullFrog-snapshot densities, matching
    every other production force path): each band's force field is PROLONGATED (the exact adjoint
    of however many `local_restrict` steps built that band's density -- see `prolongate`) back to
    the fine mesh before gathering there, rather than gathered directly at the coarse resolution.
    """
    res_a = res_pm // factor_a
    res_b = res_a // factor_b
    dx_a = boxsize / res_a
    dx_b = boxsize / res_b
    shape_fine = (res_pm,) * delta_fine.ndim
    shape_a = (res_a,) * delta_fine.ndim

    delta_a = local_restrict(delta_fine, factor_a, half_width)
    delta_b = local_restrict(delta_a, factor_b, half_width)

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

    # `prolongate` is the EXACT linear-algebra adjoint of `local_restrict` (needed for momentum
    # conservation -- see docstring), but zero-insertion-then-unit-sum-kernel-convolution has a
    # DC gain of ~1/factor**ndim per step (verified numerically: prolongating a constant field
    # reproduces exactly 1/factor**3, to <0.06% ripple from Hann-window tapering), so it
    # systematically UNDER-scales amplitude relative to the true field value. Compensating by a
    # GLOBAL CONSTANT factor**ndim per step restores correct amplitude while leaving momentum
    # conservation exactly intact (scaling an exactly-zero-mean quantity by any constant is still
    # exactly zero-mean).
    ndim = delta_fine.ndim
    grids_a = force_grids(delta_a, G_a, dx_a)
    grids_a_fine = [prolongate(g, factor_a, half_width, shape_fine) * factor_a ** ndim for g in grids_a]

    grids_b = force_grids(delta_b, G_b, dx_b)
    grids_b_a = [prolongate(g, factor_b, half_width, shape_a) * factor_b ** ndim for g in grids_b]
    grids_b_fine = [prolongate(g, factor_a, half_width, shape_fine) * factor_a ** ndim for g in grids_b_a]

    A_a = gather_fine(grids_a_fine)
    A_b = gather_fine(grids_b_fine)
    return A_a + A_b
