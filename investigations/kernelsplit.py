"""Range-based Green's function split (long-range smooth + short-range compact), per the
user's specification: the order-based split (analytic 2LPT + residual) does not telescope --
Poisson is linear in delta, so the base channel must supply G[delta_2lpt] exactly, and the
production 2LPT force (Rampf, List & Hahn Eq 3.13) is only its 2nd-order truncation. At z=0 the
missing higher-order terms are O(1), which is exactly why the coefficient ablation
(probe_split_coefficient.py) found nothing: no scalar coefficient repairs a truncation-order gap.

This module implements the alternative: split the Green's function itself, not the density by
perturbative order.

    G_long(k)  = G(k) exp(-k^2 rs^2)
    G_short(k) = G(k) [1 - exp(-k^2 rs^2)]

Both channels are then EXACT at every order for whatever density sources them (there is no more
perturbative truncation anywhere) -- G_long + G_short = G identically, so BullFrog's
grad.A|x_mis = -delta(x_mis) elliptic relation holds exactly by construction, without needing an
analytic 2LPT correction term at all.

This module implements the EXACT (spectral, both channels via FFT) version first, to test the
core hypothesis -- does a range-based split actually close the z=0 mismatch -- decoupled from the
separate (and secondary, for this question) engineering question of whether the short-range
channel can be made cheap via local hyperbolic relaxation instead of an FFT. DESIGN.md's "no FFT
except the one-off warm start" mandate is deliberately relaxed here; this is a diagnostic to
isolate the accuracy question before touching cost.
"""
import jax
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel
from discodj.core.scatter_and_gather import gather

from hyppm import hyperbolic

__all__ = [
    "green_split_kernels", "long_short_force_spectral", "monolithic_force_spectral",
    "restrict", "prolongate", "long_range_force_coarse", "short_range_relaxation",
    "hyperbolic_acceleration_local",
]


def restrict(delta_fine, factor):
    """Block-average restriction fine -> coarse (local, no FFT). factor = res_fine // res_coarse."""
    shape = delta_fine.shape
    dim = len(shape)
    res_coarse = shape[0] // factor
    reshaped = delta_fine.reshape(sum(([res_coarse, factor] for _ in range(dim)), []))
    axes_to_mean = tuple(2 * i + 1 for i in range(dim))
    return reshaped.mean(axis=axes_to_mean)


def prolongate(delta_coarse, factor):
    """Piecewise-constant prolongation coarse -> fine (local, no FFT): repeat each cell factor^dim times."""
    out = delta_coarse
    for ax in range(delta_coarse.ndim):
        out = jnp.repeat(out, factor, axis=ax)
    return out


def long_range_force_coarse(delta_coarse, pos, boxsize, res_coarse, n_part_tot, dtype_num=64, worder=2,
                            grad_order=4):
    """Long-range force: monolithic Poisson solve ON THE COARSE MESH (cheap FFT, small grid),
    gradient computed there, then gathered (interpolated) directly at particle positions.
    """
    dim = delta_coarse.ndim
    shape = delta_coarse.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    fdelta = jnp.fft.rfftn(delta_coarse)
    fphi = G_hat * fdelta
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
    return jnp.stack([
        gather(grids[ax], pos, n_part_tot=n_part_tot, res=res_coarse, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


def short_range_relaxation(phi_short, phi_short_prev, delta_short, dx, deta, cs, tau, n_sub):
    """Run hyppm's own damped-wave relaxation (unmodified) for n_sub substeps, sourced by
    delta_short instead of a 2LPT residual. Warm-started from (phi_short, phi_short_prev) carried
    across BullFrog steps. Finite n_sub (chosen so the wave has propagated ~r_cut, not fully
    relaxed to the box scale) is what makes this a SHORT-RANGE-only approximation -- see module
    docstring and RESULTS.md for the propagation-distance argument.
    """
    def body(carry, _):
        a, b = carry
        return hyperbolic.step(a, b, delta_short, dx, deta, cs, tau), None

    (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=n_sub)
    return phi_short, phi_short_prev


def hyperbolic_acceleration_local(phi_short, pos, dx, boxsize, res_pm, dtype_num=64, worder=2):
    """Local force extraction from phi_short -- identical in spirit to
    forcesplit.hyperbolic_acceleration (local central-difference gradient, CIC-gathered), kept
    here as a thin standalone wrapper so this module doesn't depend on forcesplit's 2LPT-specific
    docstring/context."""
    from hyppm.operators import gradient
    dim = phi_short.ndim
    n_part_tot = pos.shape[0]
    acc_grid = [-gradient(phi_short, dx, axis=ax) for ax in range(dim)]
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


def green_split_kernels(shape, boxsize, rs, dtype_num=64):
    """(G_long_hat, G_short_hat, G_hat): potential Green's functions on an rfftn grid.

    G_hat is DISCO-DJ's own inv_laplace_kernel (order=0), i.e. solves grad^2 phi = delta with the
    zero mode set to zero -- the SAME convention driver.fft_poisson_solve already uses. The split
    is a pure multiplicative Fourier-space filter, so G_long + G_short = G_hat identically (to
    floating point precision) for any rs, independent of delta -- this is what the completeness
    gate below checks was implemented correctly (kernel algebra), not a numerical accuracy
    question yet.
    """
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    filt = jnp.exp(-k2 * rs ** 2)
    return G_hat * filt, G_hat * (1.0 - filt), G_hat


def long_short_force_spectral(delta, dx, boxsize, rs, pos, res_pm, n_part_tot, dtype_num=64, worder=2,
                              grad_order=4):
    """Exact (both channels spectral) long+short force at particle positions, from density delta.

    :param delta: density contrast on the fine mesh, shape (res_pm,)*dim
    :param pos: particle positions to gather the force at
    :return: (A_long, A_short) each (n_part_tot, dim); A_long + A_short is the exact total force
    """
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    filt = jnp.exp(-k2 * rs ** 2)
    G_long_hat = G_hat * filt
    G_short_hat = G_hat * (1.0 - filt)

    fdelta = jnp.fft.rfftn(delta)
    fphi_long = G_long_hat * fdelta
    fphi_short = G_short_hat * fdelta

    def force_grid(fphi):
        grids = []
        for ax in range(dim):
            grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
            grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
        return grids

    long_grid = force_grid(fphi_long)
    short_grid = force_grid(fphi_short)

    def gather_vec(grid):
        return jnp.stack([
            gather(grid[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                   dtype_num=dtype_num, worder=worder)
            for ax in range(dim)
        ], axis=-1)

    return gather_vec(long_grid), gather_vec(short_grid)


def monolithic_force_spectral(delta, boxsize, pos, res_pm, n_part_tot, dtype_num=64, worder=2, grad_order=4):
    """Exact monolithic FFT force (no split), for completeness-gate comparison."""
    dim = delta.ndim
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    fdelta = jnp.fft.rfftn(delta)
    fphi = G_hat * fdelta
    grids = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=grad_order, with_jax=True)
        grids.append(-jnp.fft.irfftn(grad_k * fphi, s=shape))
    return jnp.stack([
        gather(grids[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)
