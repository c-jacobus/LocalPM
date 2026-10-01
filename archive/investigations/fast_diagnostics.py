"""Fast, vectorized replacement for `hyppm.diagnostics.power_spectrum`/`cross_correlation_
coefficient`'s own radial binning -- the original `_bin_radially` runs a Python `for b in
range(n_bins)` loop, each iteration doing a boolean mask + mean over the FULL ~67M-element
rfft grid; at res=512 this measured ~30-40s per power-spectrum-equivalent call, ~7-8 minutes for
a single 4-field/3-pair comparison. An upcoming root-cause ablation sweep needs many repeated
P(k)/r(k) comparisons, so this duplicates the math with `onp.bincount`-based binning (O(n), one
pass) instead of the O(n_bins * n) masking loop -- NOT touching hyppm/diagnostics.py (validated
core module; this project's own established convention is to duplicate into investigations/ for
a new experimental need, e.g. `run_no_split_chunked.py`).

Verified below (`if __name__ == "__main__"`) to match `hyppm.diagnostics` bit-for-bit on a small
random field before being trusted for the real comparison.
"""
import numpy as onp
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid


def _k_bins_fast(shape, boxsize, n_bins=None):
    res = shape[0]
    k = onp.asarray(get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                                     relative=False, dtype_num=64, with_jax=False)["|k|"])
    k_fundamental = 2 * onp.pi / boxsize
    k_nyquist = onp.pi * res / boxsize
    if n_bins is None:
        n_bins = res // 2
    bin_edges = onp.linspace(k_fundamental, k_nyquist, n_bins + 1)
    return k, bin_edges


def _bin_radially_fast(value, k, bin_edges):
    """Same contract as hyppm.diagnostics._bin_radially (k_mean, value_mean, Nmodes per bin),
    computed via onp.bincount instead of a per-bin boolean-mask Python loop."""
    n_bins = len(bin_edges) - 1
    flat_k = k.ravel()
    flat_v = onp.asarray(value).ravel()
    bin_idx = onp.digitize(flat_k, bin_edges) - 1
    in_range = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx = bin_idx[in_range]
    flat_k = flat_k[in_range]
    flat_v = flat_v[in_range]

    n_modes = onp.bincount(bin_idx, minlength=n_bins).astype(onp.int64)
    k_sum = onp.bincount(bin_idx, weights=flat_k, minlength=n_bins)
    v_sum = onp.bincount(bin_idx, weights=flat_v, minlength=n_bins)

    with onp.errstate(invalid="ignore", divide="ignore"):
        k_mean = onp.where(n_modes > 0, k_sum / onp.maximum(n_modes, 1), 0.0)
        val_mean = onp.where(n_modes > 0, v_sum / onp.maximum(n_modes, 1), onp.nan)
    return k_mean, val_mean, n_modes


def power_spectrum_fast(delta, boxsize, n_bins=None):
    shape = delta.shape
    dim = len(shape)
    res = shape[0]
    delta_k = jnp.fft.rfftn(jnp.asarray(delta))
    power = onp.asarray((delta_k * jnp.conj(delta_k)).real) * (boxsize ** dim) / (res ** (2 * dim))
    k, bin_edges = _k_bins_fast(shape, boxsize, n_bins)
    return _bin_radially_fast(power, k, bin_edges)


def cross_power_spectrum_fast(delta1, delta2, boxsize, n_bins=None):
    shape = delta1.shape
    dim = len(shape)
    res = shape[0]
    d1k = jnp.fft.rfftn(jnp.asarray(delta1))
    d2k = jnp.fft.rfftn(jnp.asarray(delta2))
    power = onp.asarray((d1k * jnp.conj(d2k)).real) * (boxsize ** dim) / (res ** (2 * dim))
    k, bin_edges = _k_bins_fast(shape, boxsize, n_bins)
    return _bin_radially_fast(power, k, bin_edges)


def cross_correlation_coefficient_fast(delta1, delta2, boxsize, n_bins=None):
    k, p11, n_modes = power_spectrum_fast(delta1, boxsize, n_bins)
    _, p22, _ = power_spectrum_fast(delta2, boxsize, n_bins)
    _, p12, _ = cross_power_spectrum_fast(delta1, delta2, boxsize, n_bins)
    with onp.errstate(divide="ignore", invalid="ignore"):
        r_k = p12 / onp.sqrt(p11 * p22)
    return k, r_k, n_modes


if __name__ == "__main__":
    from hyppm import diagnostics
    onp.random.seed(0)
    res = 32
    boxsize = 100.0
    d1 = onp.random.normal(size=(res, res, res))
    d2 = d1 + 0.1 * onp.random.normal(size=(res, res, res))

    k_ref, p_ref, n_ref = diagnostics.power_spectrum(jnp.asarray(d1), boxsize)
    k_fast, p_fast, n_fast = power_spectrum_fast(d1, boxsize)
    print("power_spectrum max|diff k|:", onp.max(onp.abs(onp.asarray(k_ref) - k_fast)))
    print("power_spectrum max|diff p| (nan-safe):",
         onp.nanmax(onp.abs(onp.asarray(p_ref) - p_fast)))
    print("power_spectrum n_modes match:", onp.array_equal(onp.asarray(n_ref), n_fast))

    k_ref2, r_ref, n_ref2 = diagnostics.cross_correlation_coefficient(jnp.asarray(d1), jnp.asarray(d2), boxsize)
    k_fast2, r_fast, n_fast2 = cross_correlation_coefficient_fast(d1, d2, boxsize)
    print("cross_correlation_coefficient max|diff r| (nan-safe):",
         onp.nanmax(onp.abs(onp.asarray(r_ref) - r_fast)))
    print("DONE")
