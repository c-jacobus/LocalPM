"""Staggered (MAC/Yee-grid) vector-field force channel -- the NOT-provably-equivalent variant of
the user's motivating question (the co-located g=gradient(phi) reformulation was already ruled
OUT analytically+numerically by the orchestrating agent; this module is the genuinely different
staggered/face-centered construction). Duplicates pieces of `hyppm/operators.py`, `hyppm/
hyperbolic.py`, `hyppm/kernelsplit.py`, and `hyppm/driver.py`'s `run_no_split` -- never edits them.

Convention (matches `staggered_adjoint_check.py`'s dense verification, extended to jnp.roll):
  D_fwd(field, dx, axis)[i] = (field[i+1] - field[i]) / dx   -- output registered at face i
      (between cell i and i+1 along `axis`), SAME array index as the input.
  D_bwd(field, dx, axis)[i] = (field[i] - field[i-1]) / dx   -- output registered at face i-1
      (between cell i-1 and i along `axis`).
  Verified exactly (dense n=8 check): D_fwd^T = -D_bwd (NOT D_fwd^T = D_fwd, NOT D_fwd^T = +D_bwd
  -- the "eleventh session" bug class). D_bwd(D_fwd(.)) == D_fwd(D_bwd(.)) == operators.
  apply_laplacian(., dx) exactly (same 3-point stencil coefficients; a circulant operator's
  spectrum doesn't depend on where its own array's physical origin sits) -- so L'(g), the
  Laplacian-like self-map g's own recursion needs, is `operators.apply_laplacian` directly, no new
  stencil implementation required. Verified numerically below (`verify_L_prime_matches_laplacian`).

Design ("Design A", per the task's explicit source convention): for axis `a`,
  source_a = D_fwd(delta_res, dx, axis=a)   -- registers the source on axis a's OWN face grid.
  g_a's recursion: reuse `hyperbolic.step`/`step_inverse` UNMODIFIED (verified below that this is
  legitimate: the recursion only ever calls `apply_laplacian` on its own state array, which is
  exactly L' when applied to a face-registered array -- no new physics, same coefficients).
  Force extraction: g_a is registered at physical position (i+0.5)*dx along axis a (array index i
  <-> physical (i+0.5)*dx, vs delta_res's own index i <-> i*dx) -- so gathering the TRUE force at
  a particle's real position requires querying g_a with the position shifted by -0.5*dx along axis
  a (`shift_sign=-1` below), NOT the unshifted particle position. `shift_sign=+1` (the "wrong sign"
  control) and D_bwd-sourced variants are also implemented, to let the momentum-conservation check
  map out the full small combinatorial space explicitly rather than assuming the "obviously right"
  one is exactly right.
"""
import numpy as onp
import jax
import jax.numpy as jnp

from discodj.core.scatter_and_gather import gather

from hyppm import hyperbolic
from hyppm.operators import apply_laplacian

__all__ = ["D_fwd", "D_bwd", "verify_L_prime_matches_laplacian", "staggered_source",
          "staggered_acceleration", "field_subcycle_stagg"]


def D_fwd(field, dx, axis):
    """Forward staggered difference along `axis`; output at face i (between cell i, i+1)."""
    return (jnp.roll(field, -1, axis=axis) - field) / dx


def D_bwd(field, dx, axis):
    """Backward staggered difference along `axis`; output at face i-1 (between cell i-1, i)."""
    return (field - jnp.roll(field, 1, axis=axis)) / dx


def verify_L_prime_matches_laplacian(shape=(6, 6, 6), dx=1.3, seed=0):
    """Numeric (not just 1D-dense) check, 3D jnp.roll operators: D_bwd(D_fwd(g)) ==
    D_fwd(D_bwd(g)) == apply_laplacian(g, dx), for EVERY axis independently and for the full 3D
    sum. Returns the max abs relative error found (should be ~0)."""
    key = jax.random.PRNGKey(seed)
    g = jax.random.normal(key, shape, dtype=jnp.float64)
    errs = []
    for axis in range(3):
        comp1 = D_bwd(D_fwd(g, dx, axis), dx, axis)
        comp2 = D_fwd(D_bwd(g, dx, axis), dx, axis)
        # 1-axis-only analytic Laplacian stencil for comparison
        lap_1axis = (jnp.roll(g, -1, axis=axis) + jnp.roll(g, 1, axis=axis) - 2.0 * g) / dx ** 2
        errs.append(float(jnp.abs(comp1 - lap_1axis).max()))
        errs.append(float(jnp.abs(comp2 - lap_1axis).max()))
    # full 3D: sum of axis-wise D_bwd(D_fwd(.)) over all 3 axes == apply_laplacian
    full = sum(D_bwd(D_fwd(g, dx, axis), dx, axis) for axis in range(3))
    errs.append(float(jnp.abs(full - apply_laplacian(g, dx)).max()))
    return max(errs)


def staggered_source(delta_res, dx, axis, kind="fwd"):
    """Per-axis source for g_axis's recursion. kind='fwd' -> D_fwd(delta_res, dx, axis) (Design A,
    the task's default); kind='bwd' -> D_bwd(delta_res, dx, axis) (Design B, mirror image)."""
    fn = D_fwd if kind == "fwd" else D_bwd
    return fn(delta_res, dx, axis)


def field_subcycle_stagg(g, g_prev, source, dx, deta, cs, tau, m):
    """Run m substeps of the UNMODIFIED `hyperbolic.step` recursion on a face-registered field g,
    sourced by a face-registered `source` (from `staggered_source`). Identical in structure to
    `driver.field_subcycle` -- duplicated here only to avoid importing driver's private loop, not
    because anything about the recursion itself differs (see module docstring: L' == apply_laplacian
    exactly, so hyperbolic.step's own internals are unmodified physics regardless of what array/
    source you feed them)."""
    def body(carry, _):
        a, b = carry
        return hyperbolic.step(a, b, source, dx, deta, cs, tau), None
    (g, g_prev), _ = jax.lax.scan(body, (g, g_prev), None, length=m)
    return g, g_prev


def staggered_acceleration(g_list, pos, dx, boxsize, res_pm, n_part_tot, shift_sign=-1,
                           dtype_num=64, worder=2):
    """Gather the 3 face-registered force components at the CORRECTLY shifted position.

    :param g_list: [g_x, g_y, g_z], each face-registered along its own axis (Design A: array index
        i <-> physical position (i+0.5)*dx along that axis; Design B (kind='bwd' source): index i
        <-> (i-0.5)*dx -- use shift_sign=+1 for Design B's mirror-image registration).
    :param shift_sign: -1 for Design A (D_fwd source: query position shifted DOWN by 0.5*dx along
        the gathered axis, i.e. gather(g_axis, pos - 0.5*dx*e_axis)); +1 for Design B (D_bwd
        source); passing the WRONG sign for a given source kind is a deliberate control used by
        the momentum-conservation sweep, not a supported "normal" mode.
    :return: (n_part_tot, 3) force array, NOT yet negated (caller applies the sign the same way
        `kernelsplit.short_range_acceleration` does, i.e. this function itself returns -gather(g)).
    """
    dim = 3
    accs = []
    for axis in range(dim):
        shift = onp.zeros(dim)
        shift[axis] = shift_sign * 0.5 * dx
        pos_shifted = pos + jnp.asarray(shift, dtype=pos.dtype)
        accs.append(-gather(g_list[axis], pos_shifted, n_part_tot=n_part_tot, res=res_pm,
                            boxsize=boxsize, dtype_num=dtype_num, worder=worder))
    return jnp.stack(accs, axis=-1)
