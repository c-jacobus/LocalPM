"""Long-range channel of the split gravity solver (GRAVITY_SPLIT_SOLVER.md sec 2.2): the L0 solve.

This module holds the isolated-boundary Poisson solve on the L0 grid (step 5 of the chain). The
transfer stages (G_sigma, restriction, prolongation, fine gradient) are added for G2.

Convention: grad^2 phi = rho (DISCO-DJ normalisation, rho a density contrast times cell volume
factors as the caller defines). In the shared multigrid's form (b - L) u = f this is b = 0,
u = phi, f = -rho.

Isolated boundaries (C2). The L0 domain is n^3 interior nodes (n odd, `hyppm.mg` Dirichlet
geometry), spacing h, node i at x_i = (i + 1) h. The potential outside is given by the multipole
expansion of the source about its own centroid, to quadrupole order:

    phi(x) = -(1/4 pi) [ M / r + p . r / r^3 + (1/2) Q_ij r_i r_j / r^5 ],  Q_ij = sum m (3 x_i x_j - r^2 delta_ij)

evaluated on the J-thick shell the stencil needs (J = 2 for the 4th-order operator), and moved into
the right-hand side (`hyppm.mg.dirichlet_rhs`). Padding the domain beyond the source's support (the
Horowitz practice) makes the truncation of the expansion negligible; G1 measures it.

Solve: `n_v` V-cycles of the 7-point operator from zero, then `n_dc` defect-correction sweeps to the
4th-order stencil (-1, 16, -30, 16, -1)/12. With a symmetric smoother the homogeneous map
f -> u is SYMMETRIC (a polynomial in M A_hi times M, M and A_hi symmetric), so its VJP is the same
solve: `solve_homogeneous` carries a custom_vjp and no iteration is taped (C4). The boundary map
rho -> shell values is linear and transposed by JAX exactly.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from ... import mg


def _node_coords(n, h, J=0, dtype=jnp.float64):
    """Coordinates of nodes -J .. n-1+J (interior 0..n-1 at (i + 1) h), in the field's dtype
    (a float64 arange under x64 would silently promote a float32 solve: G1 first run)."""
    return (jnp.arange(-J, n + J, dtype=dtype) + 1.0) * h


def multipoles(rho, h):
    """Monopole, dipole, quadrupole of rho (weights = rho * h^3) about its centroid-free origin
    at the domain centre."""
    n = rho.shape[0]
    x = _node_coords(n, h, dtype=rho.dtype) - 0.5 * (n + 1) * h
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
    w = rho * h ** 3
    M = jnp.sum(w)
    r = jnp.stack([X, Y, Z])
    p = jnp.einsum("ixyz,xyz->i", r, w)
    r2 = X ** 2 + Y ** 2 + Z ** 2
    Q = 3 * jnp.einsum("ixyz,jxyz,xyz->ij", r, r, w) - jnp.eye(3, dtype=rho.dtype) * jnp.sum(r2 * w)
    return M, p, Q


def shell_values(rho, h, J):
    """Multipole potential on the full (n + 2J)^3 grid (only its J-shell is used)."""
    n = rho.shape[0]
    M, p, Q = multipoles(rho, h)
    x = _node_coords(n, h, J, dtype=rho.dtype) - 0.5 * (n + 1) * h
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
    r2 = X ** 2 + Y ** 2 + Z ** 2
    r2 = jnp.where(r2 > 0, r2, 1.0)
    r = jnp.sqrt(r2)
    R = jnp.stack([X, Y, Z])
    dip = jnp.einsum("i,ixyz->xyz", p, R) / r ** 3
    quad = 0.5 * jnp.einsum("ij,ixyz,jxyz->xyz", Q, R, R) / r ** 5
    return (-(M / r + dip + quad) / (4 * float(jnp.pi))).astype(rho.dtype)


def _solve_hom(f, h, n_v, n_dc, smoother):
    kw = dict(smoother=smoother)
    if n_dc == 0:
        return mg.mg_apply(f, 0.0, h, mg.TAPS_2ND, n_v, "dirichlet", **kw)
    return mg.defect_correct(f, 0.0, h, mg.TAPS_2ND, mg.TAPS_4TH, n_v, n_dc, "dirichlet", **kw)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def solve_homogeneous(f, h, n_v, n_dc, smoother="rbgs"):
    """Homogeneous-Dirichlet solve of -L_hi u = f (fixed counts). Symmetric: VJP = same solve."""
    return _solve_hom(f, h, n_v, n_dc, smoother)


def _fwd(f, h, n_v, n_dc, smoother):
    return _solve_hom(f, h, n_v, n_dc, smoother), None


def _bwd(h, n_v, n_dc, smoother, _res, g):
    return (_solve_hom(g, h, n_v, n_dc, smoother),)


solve_homogeneous.defvjp(_fwd, _bwd)


def solve_isolated(rho, h, n_v=4, n_dc=2, smoother="rbgs", bc="multipole"):
    """phi on the L0 interior with isolated boundaries: grad^2 phi = rho.
    bc = "multipole": quadrupole-order boundary values; "zero": plain zero Dirichlet (padding only)."""
    taps = mg.TAPS_4TH if n_dc > 0 else mg.TAPS_2ND
    f = -rho
    if bc == "multipole":
        J = (len(taps) - 1) // 2
        f = mg.dirichlet_rhs(f, shell_values(rho, h, J), h, taps)
    return solve_homogeneous(f.astype(rho.dtype), h, n_v, n_dc, smoother)


# ============================================================================= transfer chain (G2)
import numpy as _onp  # noqa: E402


def gaussian_taps(sigma, h, support=4.0):
    """Sampled, normalised 1D Gaussian, half-width ceil(support sigma / h) (sigma >> h here)."""
    J = int(_onp.ceil(support * sigma / h))
    j = _onp.arange(-J, J + 1)
    w = _onp.exp(-0.5 * (j * h / sigma) ** 2)
    return tuple(float(v) for v in w / w.sum())


def _conv_axis(u, taps, axis, bc):
    J = (len(taps) - 1) // 2
    out = 0.0
    for j in range(-J, J + 1):
        out = out + taps[j + J] * mg.shift(u, j, axis, bc)
    return out


def gaussian_fine(rho, sigma, h, bc="periodic"):
    """Separable G_sigma. Periodic: the IC code's tuned VALID convolution on a wrap pad (a roll-sum
    of 57 taps per axis took ~0.4 s at 512^3). Dirichlet (zero outside): the roll form."""
    t = gaussian_taps(sigma, h)
    if bc == "periodic":
        from ...ic import sepconv as _sc
        J = (len(t) - 1) // 2
        for a in (2, 1, 0):
            pad = [(0, 0)] * 3
            pad[a] = (J, J)
            rho = _sc.conv1d_valid(jnp.pad(rho, pad, mode="wrap"), t, a)
        return rho
    for a in range(3):
        rho = _conv_axis(rho, t, a, bc)
    return rho


def lagrange_weights(F, order):
    """1D interpolation weights from coarse nodes to the F fine points of one coarse cell.
    order 5: 6-point (quintic) Lagrange on coarse nodes -2..3; order 1: linear on 0..1.
    Returns (offsets, W) with W[t, m] the weight of coarse node offsets[m] at fine sub-position t/F."""
    nodes = _onp.arange(-2, 4) if order == 5 else _onp.arange(0, 2)
    W = _onp.zeros((F, len(nodes)))
    for t in range(F):
        x = t / F
        for m, xm in enumerate(nodes):
            others = [xo for xo in nodes if xo != xm]
            W[t, m] = _onp.prod([(x - xo) / (xm - xo) for xo in others])
    return nodes, W


def prolong_lagrange(c, F, order=5, axes=(0, 1, 2)):
    """Periodic tensor-product Lagrange interpolation, coarse node j at fine index F j."""
    nodes, W = lagrange_weights(F, order)
    for a in axes:
        n = c.shape[a]
        parts = []
        for t in range(F):
            acc = 0.0
            for m, off in enumerate(nodes):
                if W[t, m] != 0.0:
                    acc = acc + float(W[t, m]) * jnp.roll(c, -int(off), a)
            parts.append(acc)
        c = jnp.stack(parts, axis=a + 1).reshape(c.shape[:a] + (F * n,) + c.shape[a + 1:])
    return c


def restrict_lagrange(f, F, order=5):
    """R = P^T / F^3 (mass-weighted average), the exact transpose of `prolong_lagrange` scaled,
    written out per axis: P: f[F j + t] = sum_m W[t, m] c[j + off_m]  =>
    P^T: r[i] = sum_t sum_m W[t, m] f[F (i - off_m) + t]."""
    nodes, W = lagrange_weights(F, order)
    for a in range(3):
        n = f.shape[a] // F
        ft = jnp.moveaxis(f, a, 0).reshape((n, F) + tuple(s for i, s in enumerate(f.shape) if i != a))
        acc = 0.0
        for t in range(F):
            for m, off in enumerate(nodes):
                if W[t, m] != 0.0:
                    acc = acc + float(W[t, m]) * jnp.roll(ft[:, t], int(off), 0)
        f = jnp.moveaxis(acc, 0, a)
    return f / F ** 3


def _restrict_axis(f, F, a, nodes, W):
    n = f.shape[a] // F
    ft = jnp.moveaxis(f, a, 0).reshape((n, F) + tuple(s for i, s in enumerate(f.shape) if i != a))
    acc = 0.0
    for t in range(F):
        for m, off in enumerate(nodes):
            if W[t, m] != 0.0:
                acc = acc + float(W[t, m]) * jnp.roll(ft[:, t], int(off), 0)
    return jnp.moveaxis(acc, 0, a)


def _gauss_axis(f, taps, a):
    from ...ic import sepconv as _sc
    J = (len(taps) - 1) // 2
    pad = [(0, 0)] * 3
    pad[a] = (J, J)
    return _sc.conv1d_valid(jnp.pad(f, pad, mode="wrap"), taps, a)


def gaussian_restrict(f, sigma, h, F, order=5):
    """restrict_lagrange(gaussian_fine(f, sigma, h), F, order) (periodic) with the two separable operators INTERLEAVED per axis
    (2026-10-23): each axis is smoothed and then restricted before the next is smoothed, so the 2nd / 3rd Gaussian passes run on
    arrays 4x / 16x smaller. Equal to the composition up to float summation order (operators along different axes commute)."""
    t = gaussian_taps(sigma, h)
    nodes, W = lagrange_weights(F, order)
    for a in range(3):
        f = _restrict_axis(_gauss_axis(f, t, a), F, a, nodes, W)
    return f / F ** 3


def prolong_gaussian(c, F, sigma, h, order=5):
    """gaussian_fine(prolong_lagrange(c, F, order), sigma, h) (periodic), interleaved per axis: the transpose of
    gaussian_restrict up to the 1 / F^3. The 1st / 2nd Gaussian passes run on arrays 16x / 4x smaller than the fine one."""
    t = gaussian_taps(sigma, h)
    for a in range(3):
        c = _gauss_axis(prolong_lagrange(c, F, order, axes=(a,)), t, a)
    return c


def grad4_fine(phi, h, bc="periodic"):
    c = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)      # (u(x-2)... u(x+2)) derivative
    out = []
    for a in range(3):
        g = 0.0
        for j, cj in enumerate(c):
            if cj != 0.0:
                g = g + cj * mg.shift(phi, -(j - 2), a, bc)
        out.append(g / h)
    return jnp.stack(out)


def _solve_periodic(rho, h, n_v, n_dc, smoother):
    f = -(rho - jnp.mean(rho))
    if n_dc == 0:
        return mg.mg_apply(f, 0.0, h, mg.TAPS_2ND, n_v, "periodic", smoother=smoother)
    return mg.defect_correct(f, 0.0, h, mg.TAPS_2ND, mg.TAPS_4TH, n_v, n_dc, "periodic", smoother=smoother)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def solve_periodic(rho, h, n_v=2, n_dc=2, smoother="rbgs"):
    """grad^2 phi = rho on a periodic L0 grid. The fixed-count map is SYMMETRIC (symmetric V-cycle,
    defect correction a polynomial in M A times M, the mean projection symmetric), so its VJP is the
    same solve: no differentiation through the V-cycles (that made the mosaic's long-range VJP take
    6.5 min to compile)."""
    return _solve_periodic(rho, h, n_v, n_dc, smoother)


solve_periodic.defvjp(lambda rho, h, n_v, n_dc, sm: (_solve_periodic(rho, h, n_v, n_dc, sm), None),
                      lambda h, n_v, n_dc, sm, _r, g: (_solve_periodic(g, h, n_v, n_dc, sm),))


def long_range_l0_potential_periodic(rho_fine, h_fine, F=4, alpha=1.8, order=5, n_v=2, n_dc=2):
    """phi_L on the L0 grid only (what a precomputed long range stores: (res/F)^3 per step)."""
    h_lo = F * h_fine
    g = gaussian_fine(rho_fine, alpha * h_lo, h_fine)
    return solve_periodic(restrict_lagrange(g, F, order), h_lo, n_v, n_dc)


def force_from_l0_potential(phi_lo, h_fine, F=4, order=5):
    return -grad4_fine(prolong_lagrange(phi_lo, F, order), h_fine)


def long_range_potential_periodic(rho_fine, h_fine, F=4, alpha=1.8, order=5, n_v=2, n_dc=2):
    """phi_L on the fine grid (periodic): P S_L0 (P^T/F^3) G_sigma rho, sigma = alpha h_lo."""
    h_lo = F * h_fine
    g = gaussian_fine(rho_fine, alpha * h_lo, h_fine)
    r = restrict_lagrange(g, F, order)
    phi_lo = solve_periodic(r, h_lo, n_v, n_dc)
    return prolong_lagrange(phi_lo, F, order)


def long_range_force_periodic(rho_fine, h_fine, **kw):
    return -grad4_fine(long_range_potential_periodic(rho_fine, h_fine, **kw), h_fine)
