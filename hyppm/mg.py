"""Shared geometric multigrid for the FFT-free IC coarse level and the split-gravity L0 solver
(FFT_FREE_IC_LPT.md sec 2.5 / GRAVITY_SPLIT_SOLVER.md sec 2.2). One V-cycle, two boundary modes.

Solves (b - L) u = f with L = sum over axes of a symmetric 1D stencil `taps` (unit spacing, divided
by h^2), b >= 0 a screening constant (b = 0: Poisson; the IC real-pole solves use b > 0).

Boundary modes
  * "periodic": vertex-centred periodic grid, n even at every level (the IC gates' geometry).
  * "dirichlet": n = 2^m - 1 interior nodes, u = 0 outside (a J-thick zero shell for a J-wide
    stencil). Nonzero boundary data (isolated gravity: multipole values; see `dirichlet_rhs`) are
    moved into the right-hand side, so the solver itself is always homogeneous and LINEAR in f.

Design constraints this module keeps, because both users rely on them
  * Fixed cycle count from a zero start, never a tolerance: the map f -> u is a fixed linear
    operator (C3/C4 of the gravity spec; `mg_apply` linearity in the IC coarse level).
  * Symmetric V-cycle: same number of weighted-Jacobi sweeps before and after, restriction = P^T/8
    (full weighting vs trilinear), symmetric coarsest solve. The cycle is then self-adjoint, so the
    reverse-mode derivative of a solve is the same solve (custom_vjp, no tape).
  * Python-float stencil constants (numpy float64 constants promote float32 fields: FFT_FREE_IC
    float32 conditioning note).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

BCS = ("periodic", "dirichlet")


# ----------------------------------------------------------------------------- shifts and stencils
def shift(u, j, axis, bc):
    """u(x - j) along `axis`: periodic roll, or zero fill from outside (Dirichlet)."""
    if bc == "periodic" or j == 0:
        return jnp.roll(u, j, axis) if bc == "periodic" else u
    n = u.shape[axis]
    pad = [(0, 0)] * u.ndim
    pad[axis] = (j, 0) if j > 0 else (0, -j)
    up = jnp.pad(u, pad)
    start = 0 if j > 0 else -j
    return jax.lax.slice_in_dim(up, start, start + n, axis=axis)


def apply_stencil(u, h, taps, bc):
    """L u = sum_axes sum_j taps[j] u(x - j) / h^2 (symmetric taps, centred)."""
    J = (len(taps) - 1) // 2
    out = 0.0
    for a in range(3):
        for j in range(-J, J + 1):
            t = float(taps[j + J])
            if t != 0.0:
                out = out + t * shift(u, j, a, bc)
    return out / float(h) ** 2


def restrict_fw(r, bc):
    """Full weighting (1/4, 1/2, 1/4)^3, = trilinear prolongation transposed / 8."""
    for a in range(3):
        r = 0.25 * shift(r, 1, a, bc) + 0.5 * r + 0.25 * shift(r, -1, a, bc)
        if bc == "periodic":
            r = jax.lax.slice_in_dim(r, 0, r.shape[a], 2, axis=a)
        else:                                          # coarse i <-> fine 2i + 1
            r = jax.lax.slice_in_dim(r, 1, r.shape[a], 2, axis=a)
    return r


def prolong_tl(e, bc):
    """Trilinear prolongation."""
    for a in range(3):
        n = e.shape[a]
        if bc == "periodic":
            odd = 0.5 * (e + jnp.roll(e, -1, a))
            e = jnp.stack([e, odd], axis=a + 1).reshape(e.shape[:a] + (2 * n,) + e.shape[a + 1:])
        else:
            # fine 2i+1 = e_i ; fine 2i = (e_{i-1} + e_i)/2, zero outside; fine size 2n + 1
            left = 0.5 * (shift(e, 1, a, bc) + e)                       # fine 2i, i = 0..n-1
            last = 0.5 * jax.lax.slice_in_dim(e, n - 1, n, axis=a)      # fine 2n
            inter = jnp.stack([left, e], axis=a + 1).reshape(e.shape[:a] + (2 * n,) + e.shape[a + 1:])
            e = jnp.concatenate([inter, last], axis=a)
    return e


def _can_coarsen(shape, bc, n_coarsest):
    """Coarsen while the FIRST axis exceeds n_coarsest (the original rule, unchanged for cubes) AND
    every axis can be halved. The first-axis-only test broke anisotropic periodic grids: at
    768 x 768 x 128 the short axis reached 1 while axis 0 still read as coarsenable, and the next
    restriction/prolongation pair could not invert (shape mismatch)."""
    n = shape[0]
    if n <= n_coarsest:
        return False
    if bc == "periodic":
        return all(m % 2 == 0 and m >= 2 for m in shape)
    return all(m % 2 == 1 and m >= 3 for m in shape)


# ----------------------------------------------------------------------------- V-cycle
def _parity(shape):
    """Red (0) / black (1) checkerboard mask for a 7-point stencil."""
    # broadcast int32 index sums: `jnp.indices` under x64 builds an s64 n^3 constant that XLA then
    # spends seconds constant-folding at every level (G1 first run)
    a, b, c = (jnp.arange(n, dtype=jnp.int32) for n in shape)
    return ((a[:, None, None] + b[None, :, None] + c[None, None, :]) % 2).astype(bool)


def vcycle(u, f, b, h, taps, bc="periodic", nu=2, omega=0.7, n_coarsest=4, n_coarsest_sweeps=60,
           smoother="jacobi"):
    """One V-cycle for (b - L) u = f. The same stencil (in units of the local spacing) on every
    level; full weighting / trilinear transfers. smoother:
      * "jacobi": weighted Jacobi (omega), the IC coarse level's validated setting;
      * "rbgs": symmetric red-black Gauss-Seidel -- red then black before the coarse correction,
        black then red after -- so the cycle stays self-adjoint (the post-smoother is the adjoint
        of the pre-smoother). Exact colouring only for the 7-point stencil (3 taps)."""
    D = b - 3 * float(taps[(len(taps) - 1) // 2]) / float(h) ** 2
    A = lambda v: b * v - apply_stencil(v, h, taps, bc)
    if smoother == "rbgs":
        assert len(taps) == 3, "red-black colouring needs the 7-point stencil"
        black = _parity(u.shape)

        def colour(v, mask):
            return jnp.where(mask, v + (f - A(v)) / D, v)

        pre = lambda v: colour(colour(v, ~black), black)
        post = lambda v: colour(colour(v, black), ~black)
    else:
        pre = post = lambda v: v + omega * (f - A(v)) / D
    for _ in range(nu):
        u = pre(u)
    if _can_coarsen(u.shape, bc, n_coarsest):
        rc = restrict_fw(f - A(u), bc)
        u = u + prolong_tl(vcycle(jnp.zeros_like(rc), rc, b, 2 * h, taps, bc, nu, omega,
                                  n_coarsest, n_coarsest_sweeps, smoother), bc)
    else:
        # fori_loop, not a Python loop: 60 unrolled sweeps at the coarsest level of every V-cycle were
        # most of the trace (the mosaic HMC's long-range VJP took 6.5 min to lower and compile)
        u = jax.lax.fori_loop(0, n_coarsest_sweeps // 2, lambda i, v: post(pre(v)), u)
    for _ in range(nu):
        u = post(u)
    return u


def mg_apply(f, b, h, taps, n_cycles, bc="periodic", **kw):
    """Fixed-count V-cycles from zero (cold start, never a tolerance): a fixed linear map of f.
    `b` may be traced; the cycle loop is a fori_loop so the graph does not grow with n_cycles."""
    return jax.lax.fori_loop(0, n_cycles, lambda i, u: vcycle(u, f, b, h, taps, bc, **kw),
                             jnp.zeros_like(f))


def defect_correct(f, b, h, taps_lo, taps_hi, n_cycles, n_dc, bc="periodic", **kw):
    """Solve (b - L_hi) u = f by defect correction with the MG solver of (b - L_lo):
    u_0 = MG(f); u_{i+1} = u_i + MG(f - (b - L_hi) u_i). Fixed counts: linear in f. With L_hi the
    4th-order (-1, 16, -30, 16, -1)/12 stencil and L_lo the 7-point one this is the gravity spec's
    sec 2.2 step 5."""
    solve = lambda r: mg_apply(r, b, h, taps_lo, n_cycles, bc, **kw)
    u = solve(f)
    for _ in range(n_dc):
        u = u + solve(f - (b * u - apply_stencil(u, h, taps_hi, bc)))
    return u


TAPS_2ND = (1.0, -2.0, 1.0)
TAPS_4TH = (-1.0 / 12, 16.0 / 12, -30.0 / 12, 16.0 / 12, -1.0 / 12)


def dirichlet_rhs(f, g_full, h, taps):
    """Move nonzero Dirichlet data into the right-hand side. g_full: an array of shape
    (n + 2J)^3 holding the boundary values in its J-thick outer shell (interior ignored). Returns
    f + L_shell g, so that solving the homogeneous problem with it gives the inhomogeneous one."""
    J = (len(taps) - 1) // 2
    n = f.shape[0]
    shell = g_full.at[J:J + n, J:J + n, J:J + n].set(0.0)
    Lg = apply_stencil(shell, h, taps, "periodic")        # wrap never reaches the interior (J-shell)
    return f + Lg[J:J + n, J:J + n, J:J + n]
