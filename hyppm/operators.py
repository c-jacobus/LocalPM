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

__all__ = ["apply_laplacian", "gradient", "lambda_max", "assemble_dense"]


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
