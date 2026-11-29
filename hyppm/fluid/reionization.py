"""Reionization bubbles and convolution radiative transfer on the gas mesh, FFT-free (opt-in). 2026-11-21. FLUID_RESULTS sec 14.

Both are built on ONE multi-scale operator: a Gaussian pyramid of the periodic mesh (binomial [1, 2, 1] / 4 blur per axis + 2x
restriction per level, O(N^3) in total) read back to the fine mesh by trilinear prolongation in Horner form (coarse to fine,
also O(N^3)). Level l is a near-Gaussian smoothing of width ~ 2^l cells.

Bubbles (excursion set, Furlanetto, Zaldarriaga & Hernquist 2004; 21cmFAST's algorithm with Gaussian instead of top-hat filters):
    x_ion(x) = smin(1, max_{R_l <= R_max} zeta f_*(x, R_l)),   f_*(R) = <rho S>_R / <rho>_R,
S the star-forming selection of feedback.py (a sigmoid in ln rho), zeta the ionising efficiency (photons per baryon in star-forming
gas over 1 + recombinations; calibrated to the reionization history). The max over scales is accumulated during the Horner
read-back (max(prolong(acc), level)), so it costs one pyramid.

Radiative transfer by convolution: the photo-ionisation rate of an optically thin medium with a mean free path lambda,
    Gamma(x) = sum_y Ndot(y) sigma_bar exp(-r / lambda) / (4 pi r^2),
is a convolution with an attenuated 1/r^2 kernel. The kernel is FITTED as a non-negative sum of the pyramid levels' own measured
responses (the same discrete operator, measured on a unit source: no Fourier assumption), sum_l w_l h_l(r) ~ K(r), weighted by
r^2 (photon counts per shell), so Gamma = sum_l w_l prolong^l(level_l(Ndot)) -- again one pyramid. Limits, stated: lambda is
uniform per step (the receiver-local / iterated mean free path of Davies & Furlanetto 2022 is the natural next step: weights by the
receiving cell's lambda), and attenuation is a mean-free-path exponential, not a ray integral through the actual neutral gas.
"""
from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as onp

MPC_CM = 3.0857e24
SIGMA_HI = 6.30e-18                  # cm^2 at 13.6 eV
SIGMA_BAR = SIGMA_HI * 1.5 / (1.5 + 3.0)   # photon-number average for J ~ nu^-1.5 and sigma ~ nu^-3
N_GAMMA_PER_MSUN = 4000.0 * 1.98892e33 / 1.67262e-24   # ~4000 ionising photons per stellar baryon (Salpeter-like)


def _blur1(f, ax):
    return 0.25 * (jnp.roll(f, 1, ax) + 2.0 * f + jnp.roll(f, -1, ax))


def _down(f):
    for ax in range(3):
        f = _blur1(f, ax)
    n = f.shape
    return f.reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean((1, 3, 5))


def _up(f):
    """periodic trilinear 2x prolongation (cell-centred: weights 3/4, 1/4)."""
    for ax in range(3):
        lo = 0.75 * f + 0.25 * jnp.roll(f, 1, ax)
        hi = 0.75 * f + 0.25 * jnp.roll(f, -1, ax)
        f = jnp.stack([lo, hi], ax + 1)
        sh = list(f.shape)
        sh[ax:ax + 2] = [sh[ax] * 2]
        f = f.reshape(sh)
    return f


def pyramid(f, n_levels):
    levs = [f]
    for _ in range(n_levels - 1):
        levs.append(_down(levs[-1]))
    return levs


N_SUB = 3          # widths per octave in the RT basis: level l blurred 0, 1, 3 extra binomial passes


def _blur3(f, n):
    for _ in range(n):
        for ax in range(3):
            f = _blur1(f, ax)
    return f


def _sub(lev, w_l):
    """sum_j w_l[j] blur^{p_j}(lev), p = (0, 1, 3): cascaded, 3 passes in total."""
    out = w_l[0] * lev
    b1 = _blur3(lev, 1)
    out = out + w_l[1] * b1
    return out + w_l[2] * _blur3(b1, 2)


def readback_sum(levs, w):
    """sum over levels and sub-widths, w of shape (n_levels, N_SUB) (or (n_levels,): plain levels)."""
    w = jnp.asarray(w)
    term = (lambda l: w[l] * levs[l]) if w.ndim == 1 else (lambda l: _sub(levs[l], w[l]))
    acc = term(len(levs) - 1)
    for l in range(len(levs) - 2, -1, -1):
        acc = _up(acc) + term(l)
    return acc


def readback_max(levs):
    acc = levs[-1]
    for l in range(len(levs) - 2, -1, -1):
        acc = jnp.maximum(_up(acc), levs[l])
    return acc


def n_levels_for(n, r_max_cells):
    """levels with nominal width 2^l <= r_max (at least 1, at most down to a 4^3 mesh)."""
    return int(max(1, min(int(math.log2(n)) - 1, math.floor(math.log2(max(r_max_cells, 1.0))) + 1)))


def ionized_fraction(rho, s_sf, zeta, n_levels):
    """excursion-set bubble field in [0, 1]: smooth min(1, max_l zeta <rho S>_l / <rho>_l)."""
    num = pyramid(rho * s_sf, n_levels)
    den = pyramid(rho, n_levels)
    acc = readback_max([zeta * a / jnp.maximum(b, 1e-30) for a, b in zip(num, den)])
    return acc / (1.0 + acc ** 4) ** 0.25


@functools.lru_cache(maxsize=8)
def level_responses(n, n_levels):
    """radial profiles h_l(r) of prolong^l(level_l(unit source)) on an n^3 periodic mesh (host, cached), r in cells."""
    with jax.ensure_compile_time_eval():                 # may be first called inside a trace (feedback.host_log10_mass)
        return _level_responses(n, n_levels)


def _level_responses(n, n_levels):
    f = jnp.zeros((n,) * 3, jnp.float32).at[0, 0, 0].set(1.0)
    levs = pyramid(f, n_levels)
    i = onp.fft.fftfreq(n, 1.0 / n)
    r = onp.sqrt(i[:, None, None] ** 2 + i[None, :, None] ** 2 + i[None, None, :] ** 2)
    edges = onp.concatenate([[0.0, 0.5], onp.arange(1.5, n / 2, 1.0)])
    which = onp.digitize(r.ravel(), edges) - 1
    ok = (which >= 0) & (which < len(edges) - 1)
    cnt = onp.bincount(which[ok], minlength=len(edges) - 1)
    prof = []
    for l in range(n_levels):
        for j in range(N_SUB):
            w = onp.zeros((n_levels, N_SUB)); w[l, j] = 1.0
            h = onp.asarray(readback_sum(levs, jnp.asarray(w, jnp.float32))).ravel()
            prof.append(onp.bincount(which[ok], h[ok], minlength=len(edges) - 1) / onp.maximum(cnt, 1))
    rc = 0.5 * (edges[:-1] + edges[1:]); rc[0] = 0.0
    return rc, onp.array(prof), cnt


def fit_kernel(n, n_levels, lam_cells):
    """non-negative weights w_l with sum_l w_l h_l(r) ~ exp(-r / lam) / (4 pi r^2) [1 / cell^2], weighted by shell counts;
    returns (w, relative error of the photon budget sum_r cnt K)."""
    from scipy.optimize import nnls
    rc, H, cnt = level_responses(n, n_levels)
    H = H[:, :len(cnt)]
    rr = onp.maximum(rc, 0.5)
    K = onp.exp(-rr / lam_cells) / (4.0 * math.pi * rr ** 2)
    # the source's own cell: the cell-averaged kernel (a sphere of the cell's volume), not the 1 / r^2 value at r = 1/2
    r_eq = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
    K[0] = lam_cells * (1.0 - math.exp(-r_eq / lam_cells))
    # and the discrete shells normalised to the continuum photon budget inside the fitted radius, int_0^R e^{-r/lam} dr (the
    # 1 / r^2 shell sum on a lattice over-counts it by up to 17% when lambda is a few cells, gate S3)
    R = n / 2.0 - 0.5
    K = K * lam_cells * (1.0 - math.exp(-R / lam_cells)) / float(K @ cnt)
    sw = onp.sqrt(cnt / K)                       # relative error per shell, weighted by the shell's photon share cnt K
    w, _ = nnls((H * sw).T, K * sw)
    err = abs((w @ H) @ cnt - K @ cnt) / (K @ cnt)
    return w.reshape(n_levels, N_SUB), float(err)


def gamma12_conv(ndot_cell, w, dx_phys_cm, n_levels, unit=1.0):
    """Gamma_HI / 1e-12 s^-1 from per-cell ionising photon rates [unit / s] (weights from fit_kernel, kernel in 1/cell^2).
    The constant is formed in double on the host: sigma / dx^2 alone (~1e-53) underflows float32."""
    levs = pyramid(ndot_cell, n_levels)
    return readback_sum(levs, jnp.asarray(w, ndot_cell.dtype)) * float(SIGMA_BAR / dx_phys_cm ** 2 / 1e-12 * unit)


def mfp_proper_mpc(z):
    """post-overlap mean free path at 912 A, proper Mpc (Worseck et al. 2014 fit: 37 [(1 + z) / 5]^-5.4 proper Mpc / h, h 0.7)."""
    return 37.0 / 0.7 * ((1.0 + z) / 5.0) ** -5.4
