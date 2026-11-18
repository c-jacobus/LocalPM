"""Field-level diagnostics: P(k), r(k), T(k), growth extraction (DESIGN.md sec 6).

Gate E's own note applies throughout this module: report r(k), not just
P(k) -- P(k) agreement is cheap and says nothing about phase accuracy, which
is what field-level inference depends on.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

__all__ = [
    "power_spectrum", "cross_power_spectrum", "cross_correlation_coefficient",
    "transfer_function", "fractional_growth_error", "find_k_split", "linearly_grown_field",
]


def _k_bins(shape, boxsize, n_bins=None):
    res = shape[0]
    k = onp.asarray(get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=False, full=False, relative=False,
                                     dtype_num=64, with_jax=False)["|k|"])
    k_fundamental = 2 * onp.pi / boxsize
    k_nyquist = onp.pi * res / boxsize
    if n_bins is None:
        n_bins = res // 2
    bin_edges = onp.linspace(k_fundamental, k_nyquist, n_bins + 1)
    return k, bin_edges


def _bin_radially(value, k, bin_edges):
    """Bin a real-valued array over |k| shells; return (k_mean, value_mean, Nmodes) per bin."""
    n_bins = len(bin_edges) - 1
    k_mean = onp.zeros(n_bins)
    val_mean = onp.full(n_bins, onp.nan)
    n_modes = onp.zeros(n_bins, dtype=onp.int64)
    flat_k = k.ravel()
    flat_v = onp.asarray(value).ravel()
    bin_idx = onp.digitize(flat_k, bin_edges) - 1
    for b in range(n_bins):
        mask = bin_idx == b
        n = int(mask.sum())
        n_modes[b] = n
        if n > 0:
            k_mean[b] = flat_k[mask].mean()
            val_mean[b] = flat_v[mask].mean()
    return k_mean, val_mean, n_modes


def power_spectrum(delta, boxsize, n_bins=None):
    """Binned auto power spectrum of a density-contrast field.

    :param delta: real density-contrast field, shape (res,) * dim
    :param boxsize: box size (Mpc/h)
    :param n_bins: number of linear k bins (default res // 2)
    :return: (k [h/Mpc], Pk [(Mpc/h)^dim], Nmodes)
    """
    shape = delta.shape
    dim = len(shape)
    res = shape[0]
    delta_k = jnp.fft.rfftn(delta)
    power = onp.asarray((delta_k * jnp.conj(delta_k)).real) * (boxsize ** dim) / (res ** (2 * dim))
    k, bin_edges = _k_bins(shape, boxsize, n_bins)
    return _bin_radially(power, k, bin_edges)


def cross_power_spectrum(delta1, delta2, boxsize, n_bins=None):
    """Binned cross power spectrum of two density-contrast fields on the same mesh."""
    shape = delta1.shape
    dim = len(shape)
    res = shape[0]
    d1k = jnp.fft.rfftn(delta1)
    d2k = jnp.fft.rfftn(delta2)
    cross = onp.asarray((d1k * jnp.conj(d2k)).real) * (boxsize ** dim) / (res ** (2 * dim))
    k, bin_edges = _k_bins(shape, boxsize, n_bins)
    return _bin_radially(cross, k, bin_edges)


def cross_correlation_coefficient(delta1, delta2, boxsize, n_bins=None):
    """r(k) = P_12(k) / sqrt(P_11(k) P_22(k)) -- the phase-accuracy diagnostic Gate E requires."""
    k, p11, n_modes = power_spectrum(delta1, boxsize, n_bins)
    _, p22, _ = power_spectrum(delta2, boxsize, n_bins)
    _, p12, _ = cross_power_spectrum(delta1, delta2, boxsize, n_bins)
    with onp.errstate(divide="ignore", invalid="ignore"):
        r_k = p12 / onp.sqrt(p11 * p22)
    return k, r_k, n_modes


def transfer_function(delta, delta_ref, boxsize, n_bins=None):
    """T(k) = sqrt(P(k) / P_ref(k)) (DESIGN.md Gate B: T(k) = sqrt(P_hyp / P_lin))."""
    k, p, n_modes = power_spectrum(delta, boxsize, n_bins)
    _, p_ref, _ = power_spectrum(delta_ref, boxsize, n_bins)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = onp.sqrt(p / p_ref)
    return k, t_k, n_modes


def fractional_growth_error(delta, delta_lin, boxsize, n_bins=None):
    """|T(k) - 1|, the fractional growth error relative to the exact linear transfer (DESIGN.md Gate B)."""
    k, t_k, n_modes = transfer_function(delta, delta_lin, boxsize, n_bins)
    return k, onp.abs(t_k - 1.0), n_modes


def find_k_split(k, error, threshold=0.01):
    """Last k (from low-k) at which `error` drops below `threshold` and stays below for the rest
    of the supplied range (DESIGN.md Gate B: k_split).

    FIXED (see RESULTS.md "Gate B: root cause confirmed"): retardation error DECREASES with k --
    large-scale/low-k modes have the longest wave-crossing time 1/(cs k) relative to their own
    growth timescale, so they are the ones underserved by a finite wave speed; small-scale/high-k
    modes are well served (short crossing time). DESIGN.md's own quoted numbers confirm this
    ("for c_s=c/30 this gives ~1 at k=0.01, ~1e-2 at k=0.1, ~1e-3 at k=0.3" -- decreasing with k).
    So `error` starts ABOVE threshold at low k and crosses DOWN through it once, not up -- k_split
    is that descending crossing. An earlier version of this function looked for the first k where
    error rises above threshold (an ascending crossing), which returns the very first k bin
    whenever error already starts above threshold there (as it always does in practice for this
    project's cs range) -- i.e. it silently returned a meaningless "k_split" pinned to the box's
    lowest resolved k for every cs, which is what made Gate B's k_split-scaling PASS condition
    fail even after the retardation-formula fix.

    Linearly interpolates between the two bracketing bins.

    :return: k_split, or the lowest resolved k if error is below threshold everywhere (the solver
        is doing better than required at every scale probed), or +inf if error never drops below
        threshold anywhere in the supplied range (the residual channel would be unviable at every
        probed scale -- this is the condition DESIGN.md's Gate B KILL check is watching for).
    """
    above = error >= threshold
    if not onp.any(above):
        return float(k[0])
    if onp.all(above) or above[-1]:
        # Either never drops below threshold, or is still at/above it at the highest k supplied --
        # in both cases there is no confirmed descending crossing within the resolved range (a
        # non-monotonic uptick right at the edge, e.g. from mesh/CIC aliasing near Nyquist, must
        # not be reported as a spurious crossing at the second-to-last bin).
        return float("inf")
    idx = int(onp.max(onp.flatnonzero(above)))  # last index still at/above threshold
    k0, k1 = k[idx], k[idx + 1]
    e0, e1 = error[idx], error[idx + 1]
    if e1 == e0:
        return float(k1)
    frac = (threshold - e0) / (e1 - e0)
    return float(k0 + frac * (k1 - k0))


def linearly_grown_field(delta_ini, growth_ratio):
    """delta_lin(a) = delta_ini * D(a) / D(a_ini) -- the exact linear-theory reference field for Gate B."""
    return delta_ini * growth_ratio
