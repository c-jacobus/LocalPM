"""Discrete Laplacian for the static, regular, periodic Cartesian mesh (DESIGN.md sec 1, 4).

Convention throughout hyppm: DISCO-DJ normalisation grad^2 phi = delta.

The 7-point stencil is the standard second-order finite-difference Laplacian
with periodic wrap. It is symmetric negative-semidefinite with a
one-dimensional null space spanned by the constant mode (DESIGN.md sec 1,
citing Horowitz 2026 Sec 2.1) -- this is what makes an explicit leapfrog on
this operator stable at all, unlike the moving-mesh anisotropic operator it
replaces.
"""
import jax.numpy as jnp
import numpy as onp

__all__ = ["apply_laplacian", "gradient", "lambda_max", "assemble_dense", "apply_laplacian_open_xyz"]


def apply_laplacian(phi, dx):
    """Matrix-free periodic 7-point stencil Laplacian, L phi.

    :param phi: real field, shape (n, n, n)
    :param dx: isotropic grid spacing
    :return: grad^2 phi, same shape as phi
    """
    lap = -2.0 * phi.ndim * phi
    for axis in range(phi.ndim):
        lap = lap + jnp.roll(phi, 1, axis=axis) + jnp.roll(phi, -1, axis=axis)
    return lap / dx ** 2


def gradient(phi, dx, axis):
    """Local second-order central-difference gradient along one axis, periodic wrap.

    Deliberately local (not an FFT/spectral derivative): the companion
    operator to apply_laplacian, used to turn the hyperbolic solve's
    residual potential into a force without reintroducing a global
    operation (DESIGN.md sec 1, "CIC, not NUFFT").
    """
    return (jnp.roll(phi, -1, axis=axis) - jnp.roll(phi, 1, axis=axis)) / (2.0 * dx)


def lambda_max(dx):
    """Analytic maximum eigenvalue magnitude of the 3D 7-point stencil: 12/dx^2 (DESIGN.md sec 4, 5)."""
    return 12.0 / dx ** 2


def assemble_dense(n, dx, dim=3):
    """Dense assembly of the periodic 7-point Laplacian, for Gate A only (N = n**dim <= 16**3).

    Not matrix-free -- exists solely so Gate A can compute the spectrum of L
    explicitly (DESIGN.md sec 4).

    :param n: linear grid resolution per dimension
    :param dx: isotropic grid spacing
    :param dim: dimensionality
    :return: dense (n**dim, n**dim) numpy array, symmetric
    """
    N = n ** dim
    assert N <= 16 ** 3, "assemble_dense is restricted to Gate A sizes (N <= 16**3)."
    shape = (n,) * dim
    L = onp.zeros((N, N), dtype=onp.float64)
    for flat in range(N):
        idx = onp.unravel_index(flat, shape)
        L[flat, flat] = -2.0 * dim
        for axis in range(dim):
            for step in (1, -1):
                nidx = list(idx)
                nidx[axis] = (nidx[axis] + step) % n
                L[flat, onp.ravel_multi_index(tuple(nidx), shape)] += 1.0
    return L / dx ** 2


def apply_laplacian_open_xyz(phi, dx, ghosts):
    """7-point Laplacian, OPEN (non-periodic) on all 3 axes, using externally supplied ghost
    faces instead of periodic wraparound -- the operator `hyppm.chunked.run_chunk`'s open-
    boundary/buffer/2LPT-ghost architecture relies on (promoted from `investigations/
    buffer_width_test.py`, where it was first introduced and correctness-verified).

    :param ghosts: dict with keys 'x_lo','x_hi','y_lo','y_hi','z_lo','z_hi', each a 2D array
        matching the two transverse axes' extent.
    :return: same shape as `phi`.

    Reduces EXACTLY to `apply_laplacian`'s own periodic stencil if every ghost equals the array's
    own wraparound value (verified to `1e-12` in `investigations/buffer_width_test.py`'s own
    `sanity_check_open_matches_periodic`, and again -- via the general per-axis index arithmetic
    `hyppm.chunked.fine_range_to_coarse_idx` uses -- in `investigations/
    verify_chunk_momentum_periodic_limit.py`).
    """
    phi_xm1 = jnp.concatenate([ghosts["x_lo"][None, :, :], phi[:-1, :, :]], axis=0)
    phi_xp1 = jnp.concatenate([phi[1:, :, :], ghosts["x_hi"][None, :, :]], axis=0)
    phi_ym1 = jnp.concatenate([ghosts["y_lo"][:, None, :], phi[:, :-1, :]], axis=1)
    phi_yp1 = jnp.concatenate([phi[:, 1:, :], ghosts["y_hi"][:, None, :]], axis=1)
    phi_zm1 = jnp.concatenate([ghosts["z_lo"][:, :, None], phi[:, :, :-1]], axis=2)
    phi_zp1 = jnp.concatenate([phi[:, :, 1:], ghosts["z_hi"][:, :, None]], axis=2)
    lap = -6.0 * phi + phi_xm1 + phi_xp1 + phi_ym1 + phi_yp1 + phi_zm1 + phi_zp1
    return lap / dx ** 2
