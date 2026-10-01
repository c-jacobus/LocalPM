"""Cascaded half-band decimation, the revival path for idea #8 (RESULTS.md "Idea #8") once the
domain-expert critique's outcome (ii) was confirmed by `decisive_force_path_test.py`: TSC/PCS's
catastrophic accuracy loss IS genuine aliasing (not a window-normalization artifact, not a
centering/phase bug), and the magnitude is explained by realizing k=0.0645 is already 1.71x PAST
Band_B's own Nyquist (res_b=12, k_Nyq_B=0.0377) even though it is comfortably below Band_A's
(k_Nyq_A=0.1508) and the fine mesh's (k_Nyq_fine=0.6032) -- see that script's own recomputed
arithmetic block.

What's load-bearing in the windowed-sinc kernel is NOT its support in FINE cells (half_width=24,
49 taps) but its support in COARSE cells relative to the decimation factor: at factor=4,
half_width=24 gives an effective ~24/4=6 coarse-cell output-side support. No 3-4 tap kernel can
match that. The standard multirate-signal-processing answer: replace ONE factor-4 decimation stage
with a CASCADE of two factor-2 stages, each using a SHORT HALF-BAND filter -- a half-band lowpass
needs far fewer taps per stage to reach a given stopband than a single-stage factor-4 filter, and
this project's own thirteenth-session aliasing budget already found empirical evidence for exactly
this ("a milder coarsening step helps MORE than proportionally, not just proportionally" --
RESULTS.md, screened rel_err 0.050 (2x) vs 0.082 (4x) at a matched fractional Nyquist position).

Half-band filter derivation, not guessed: a half-band lowpass has its ideal cutoff at EXACTLY half
the input Nyquist (pi/2 in normalized frequency) -- this is what "half-band" means. The existing
`higher_order_mass_assignment.windowed_sinc_kernel(factor, half_width)` already implements
`h[n] = sinc(n/factor) * hann_window(n)`, normalized; at `factor=2` this IS the standard
windowed-sinc half-band design (cutoff pi/2), not a different formula -- verified directly below
(`half_band_kernel_1d`'s own docstring/assertion) that this produces the textbook half-band
signature (every even-offset tap except n=0 is exactly zero, since sin(n*pi)=0 for integer n!=0).
Reused at `factor=2`, not re-derived from scratch, because it is already the right formula.

New files only (no `hyppm/` edits): this module, plus whichever of
`validate_halfband_cascade.py`/`bench_halfband_cascade.py` end up needed for the full comparison.
"""
import jax
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import gather
from discodj.core.grids import get_fourier_grid

from hyppm import kernelsplit
import higher_order_mass_assignment as hma

__all__ = [
    "half_band_kernel_1d", "local_restrict_cascade2", "prolongate_cascade2",
    "check_adjoint_cascade", "pure_tone_amplitude_1d",
    "long_range_force_telescoped_cascade",
]


# ---------------------------------------------------------------------------
# Half-band kernel + 2-stage cascade (replaces one factor-4 restrict/prolongate hop)
# ---------------------------------------------------------------------------

def half_band_kernel_1d(half_width):
    """Windowed-sinc half-band lowpass (cutoff pi/2), `half_width` taps on each side (2*hw+1
    total, of which every even offset except 0 is analytically zero -- verified by
    `assert_half_band_zero_taps` below, called separately/eagerly in tests, NOT inline here, since
    this function must stay trace-safe (`onp.asarray` on a traced kernel fails under `jax.jit`,
    which `long_range_force_telescoped_cascade` needs). Reuses `hma.windowed_sinc_kernel`'s own
    formula at factor=2, which is already the correct half-band design (see module docstring)."""
    kernel, offsets = hma.windowed_sinc_kernel(factor=2, half_width=half_width)
    return kernel, offsets


def assert_half_band_zero_taps(half_width):
    """Eager (non-jitted) verification that `half_band_kernel_1d` really has the textbook
    half-band zero-tap property (every even offset except 0 is analytically zero, since
    sin(n*pi)=0 for integer n!=0) -- call this once in a test/validation script, not inside a
    jax.jit-traced call path (see `half_band_kernel_1d`'s own docstring for why)."""
    kernel, offsets = half_band_kernel_1d(half_width)
    k = onp.asarray(kernel)
    for i, o in enumerate(offsets):
        if o % 2 != 0 or o == 0:
            continue
        assert abs(k[i]) < 1e-12, f"half-band zero-tap property violated at offset {o}: {k[i]}"
    return True


def local_restrict_cascade2(field, kernel, offsets, use_matmul=False):
    """Two factor-2 restriction stages (same half-band kernel each stage) replacing a single
    factor-4 `local_restrict_general` call. No amplitude scaling here (matches
    `hma.local_restrict_general`'s own convention -- restriction itself is not rescaled, only
    prolongation is, per the thirteenth-session momentum-conservation fix). `use_matmul` selects
    the dense-circulant-matrix implementation per stage instead of the roll-based one -- added
    after the roll-based cascade's own full-force benchmark came out SLOWER than
    `long_range_force_matched` at res_pm=384 (unlike the restrict/prolong microbenchmark alone,
    which favors roll decisively at every resolution tested) -- see
    `bench_halfband_cascade.py`/RESULTS.md for the measured crossover."""
    restrict = hma.local_restrict_matmul_general if use_matmul else hma.local_restrict_general
    stage1 = restrict(field, kernel, offsets, 2)
    stage2 = restrict(stage1, kernel, offsets, 2)
    return stage2


def prolongate_cascade2(field_coarse, kernel, offsets, shape_fine, use_matmul=False):
    """Exact mirror of `local_restrict_cascade2`, in REVERSE stage order (coarse->mid->fine),
    each stage the exact adjoint (per `hma.prolongate_general`) of the matching restrict stage,
    with the SAME `factor**ndim` global amplitude-gain compensation
    `long_range_force_telescoped_general` applies per single-stage prolongate (thirteenth-session
    fix) -- applied once per stage here, so the total gain over both stages is `4**ndim`, matching
    what a single factor-4 prolongate would apply. Verified by `check_adjoint_cascade` below."""
    prolong = hma.prolongate_matmul_general if use_matmul else hma.prolongate_general
    ndim = len(shape_fine)
    shape_mid = tuple(s // 2 for s in shape_fine)
    mid = prolong(field_coarse, kernel, offsets, 2, shape_mid) * (2 ** ndim)
    fine = prolong(mid, kernel, offsets, 2, shape_fine) * (2 ** ndim)
    return fine


def check_adjoint_cascade(kernel, offsets, shape_fine, seed=0, dtype=jnp.float64):
    """<local_restrict_cascade2(x), y> vs <x, prolongate_cascade2(y)> for random x (fine), y
    (4x-coarse) -- WITHOUT the amplitude-gain compensation (that's a physics convention, not part
    of the exact-adjoint claim; matches `higher_order_mass_assignment.check_adjoint`'s own
    convention of checking the UNSCALED pair). Returns the relative discrepancy."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(seed))
    x = jax.random.normal(key1, shape_fine, dtype=dtype)
    shape_coarse = tuple(s // 4 for s in shape_fine)
    y = jax.random.normal(key2, shape_coarse, dtype=dtype)
    Rx = local_restrict_cascade2(x, kernel, offsets)
    shape_mid = tuple(s // 2 for s in shape_fine)
    # unscaled prolongate mirror, for the pure adjoint check only
    mid = hma.prolongate_general(y, kernel, offsets, 2, shape_mid)
    Py = hma.prolongate_general(mid, kernel, offsets, 2, shape_fine)
    lhs = float(jnp.sum(Rx * y))
    rhs = float(jnp.sum(x * Py))
    return abs(lhs - rhs) / (abs(lhs) + abs(rhs) + 1e-300)


# ---------------------------------------------------------------------------
# Pure-tone stopband characterization (same methodology as the idea-8 write-up's own root-cause
# diagnosis, RESULTS.md "Idea #8": single sinusoid of mode m on an n-point periodic line, measure
# surviving amplitude after restrict+subsample).
# ---------------------------------------------------------------------------

def pure_tone_amplitude_1d(restrict_fn, n, factor, mode):
    """Feed `restrict_fn` a single sinusoid of `mode` on an n-point periodic line (n a multiple of
    `factor`), return the surviving amplitude of the CORRESPONDING mode on the coarse (n/factor)-
    point output (fit via a DFT projection, robust to any phase shift the kernel might introduce --
    important given point 3 of the critique this investigation follows up)."""
    x = jnp.arange(n)
    tone = jnp.cos(2 * jnp.pi * mode * x / n)
    coarse = restrict_fn(tone)
    n_c = coarse.shape[0]
    xc = onp.arange(n_c)
    mode_c = mode  # same physical wavelength, expressed on the coarse grid's own index range
    if mode_c >= n_c:
        # aliased entirely off the coarse grid's own representable range; amplitude undefined in
        # the usual sense -- report projection onto the ALIASED image mode instead, if in range
        mode_c = mode_c % n_c
    cos_c = onp.cos(2 * onp.pi * mode_c * xc / n_c)
    sin_c = onp.sin(2 * onp.pi * mode_c * xc / n_c)
    # mode_c in {0, n_c/2} (DC and, for even n_c, the coarse Nyquist) have an EXACTLY zero sine
    # component analytically -- but floating-point sin(pi*integer) is only ~1e-16, not literal 0,
    # so sum(sin_c**2) is a tiny (not zero) noise floor; dividing by it amplifies floating-point
    # noise by ~1e29x (caught directly: an early version of this function returned ~3.6e13 for
    # mode_c=24/n_c=48, the coarse Nyquist, for EVERY kernel family identically -- a shared
    # numerical artifact of this estimator, not a property of any restriction operator). Handle
    # both degenerate modes explicitly instead of dividing by a near-zero denominator.
    is_degenerate = (mode_c == 0) or (n_c % 2 == 0 and mode_c == n_c // 2)
    norm = n_c if is_degenerate else onp.sum(cos_c ** 2)
    a = float(onp.sum(onp.asarray(coarse) * cos_c) / (norm + 1e-300))
    if is_degenerate:
        return abs(a)
    b = float(onp.sum(onp.asarray(coarse) * sin_c) / (onp.sum(sin_c ** 2) + 1e-300))
    return float(onp.hypot(a, b))


# ---------------------------------------------------------------------------
# Physics: 2-band telescoped long-range force using the cascade for BOTH factor-4 restriction hops
# ---------------------------------------------------------------------------

def long_range_force_telescoped_cascade(delta_fine, boxsize, mu_1, mu_0, factor_a, factor_b,
                                        pos, res_pm, n_part_tot, half_width_hb=4,
                                        dtype_num=64, worder=2, use_matmul=False):
    """Same physics as `hma.long_range_force_telescoped_general`, but replaces BOTH factor-4
    restriction/prolongation hops (delta_fine->delta_a, delta_a->delta_b, and the matching
    prolongations) with a 2-stage factor-2 half-band cascade. Requires factor_a==factor_b==4 (this
    project's fiducial config) -- a general factor decomposition into stages is possible but not
    needed here. `use_matmul`: see `local_restrict_cascade2`'s own docstring -- the roll-based
    cascade's full-force benchmark came out SLOWER than `long_range_force_matched` at res_pm=384
    despite winning decisively at the restrict/prolong-alone level; this flag tests whether that is
    a roll-vs-matmul crossover (as the ORIGINAL wide-sinc kernel showed) rather than a fundamental
    cost problem."""
    assert factor_a == 4 and factor_b == 4, "cascade currently only implements the 4=2x2 case"
    res_a = res_pm // factor_a
    res_b = res_a // factor_b
    dx_a = boxsize / res_a
    dx_b = boxsize / res_b
    shape_fine = (res_pm,) * delta_fine.ndim
    shape_a = (res_a,) * delta_fine.ndim
    ndim = delta_fine.ndim

    kernel, offsets = half_band_kernel_1d(half_width_hb)

    delta_a = local_restrict_cascade2(delta_fine, kernel, offsets, use_matmul=use_matmul)
    delta_b = local_restrict_cascade2(delta_a, kernel, offsets, use_matmul=use_matmul)

    G_a = hma.band_kernel_hat(delta_a.shape, boxsize, dx_a, mu_1, mu_0, dtype_num=dtype_num)
    G_b = hma.band_kernel_hat(delta_b.shape, boxsize, dx_b, mu_0, None, dtype_num=dtype_num)

    def force_grids(delta, G_hat, dx):
        k_vecs = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
        fphi = G_hat * jnp.fft.rfftn(delta)
        return [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, dx) * fphi, s=delta.shape) for kv in k_vecs]

    def gather_fine(grids_fine):
        return jnp.stack([
            gather(g, pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                   dtype_num=dtype_num, worder=worder)
            for g in grids_fine
        ], axis=-1)

    grids_a = force_grids(delta_a, G_a, dx_a)
    grids_a_fine = [prolongate_cascade2(g, kernel, offsets, shape_fine, use_matmul=use_matmul) for g in grids_a]

    grids_b = force_grids(delta_b, G_b, dx_b)
    grids_b_a = [prolongate_cascade2(g, kernel, offsets, shape_a, use_matmul=use_matmul) for g in grids_b]
    grids_b_fine = [prolongate_cascade2(g, kernel, offsets, shape_fine, use_matmul=use_matmul) for g in grids_b_a]

    A_a = gather_fine(grids_a_fine)
    A_b = gather_fine(grids_b_fine)
    return A_a + A_b


def long_range_force_telescoped_cascade_grid(delta_fine, boxsize, mu_1, mu_0, factor_a, factor_b,
                                             res_pm, half_width_hb=4, dtype_num=64):
    """Grid-level (ungathered) variant, mirroring `decisive_force_path_test.py`'s own
    `long_range_force_telescoped_grid` -- for the force-field-level (no-CIC) accuracy comparison."""
    assert factor_a == 4 and factor_b == 4
    res_a = res_pm // factor_a
    res_b = res_a // factor_b
    dx_a = boxsize / res_a
    dx_b = boxsize / res_b
    shape_fine = (res_pm,) * delta_fine.ndim
    shape_a = (res_a,) * delta_fine.ndim

    kernel, offsets = half_band_kernel_1d(half_width_hb)

    delta_a = local_restrict_cascade2(delta_fine, kernel, offsets)
    delta_b = local_restrict_cascade2(delta_a, kernel, offsets)

    G_a = hma.band_kernel_hat(delta_a.shape, boxsize, dx_a, mu_1, mu_0, dtype_num=dtype_num)
    G_b = hma.band_kernel_hat(delta_b.shape, boxsize, dx_b, mu_0, None, dtype_num=dtype_num)

    def force_grids(delta, G_hat, dx):
        k_vecs = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
        fphi = G_hat * jnp.fft.rfftn(delta)
        return [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, dx) * fphi, s=delta.shape) for kv in k_vecs]

    grids_a = force_grids(delta_a, G_a, dx_a)
    grids_a_fine = [prolongate_cascade2(g, kernel, offsets, shape_fine) for g in grids_a]

    grids_b = force_grids(delta_b, G_b, dx_b)
    grids_b_a = [prolongate_cascade2(g, kernel, offsets, shape_a) for g in grids_b]
    grids_b_fine = [prolongate_cascade2(g, kernel, offsets, shape_fine) for g in grids_b_a]

    return [grids_a_fine[i] + grids_b_fine[i] for i in range(delta_fine.ndim)]
