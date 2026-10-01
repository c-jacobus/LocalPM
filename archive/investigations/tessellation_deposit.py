"""TESSELLATION_AND_FUSION.md T.3: phase-space tessellation mass assignment. A static Lagrangian
tetrahedral decomposition (fixed connectivity in Lagrangian INDEX space, exactly the same
`jnp.roll`-based access pattern as the Laplacian stencil and the short-range Stencil-PM force --
STENCIL_RESULTS.md's own already-validated convention) sources the density with piecewise-
constant tets whose CURRENT volume follows from their four vertex positions, instead of a sum of
point masses -- discreteness shot noise is largely removed. Source term ONLY (T.1's own critical
scoping decision) -- the elliptic solve stays on the uniform mesh; this module never claims a
positive-definite operator, only a density.

T.2 record: DISCO-DJ's tree was searched for `tet`/`tetra`/`simplex`/`sheet`/`phase_space` and
non-CIC mass-assignment orders (`core/scatter_and_gather.py`'s own `worder`). No tetrahedral
tessellation utility exists -- what DOES exist under "sheet" is a GLOBAL Fourier/NUFFT-style
resampling (`spawn_interpolated_particles`), a different technique this project has already
excluded elsewhere (CLAUDE.md's "CIC deposition only, never NUFFT" non-negotiable). Outcome 3
applies: implemented here from scratch, reusing `scatter()`'s own unnormalised `weight=` argument
path unchanged (TESSELATION_RESULTS.md has the full account).

**The 6-tet decomposition table (Kuhn/Delaunay triangulation of a cube) -- record this explicitly,
per the brief's own warning that a wrong table is a silent bug.** For a unit cube with corner `v0`
at the Lagrangian grid point `(i,j,k)`, the 6 tets are one per permutation of the 3 axes; each tet
walks from `v0` to the opposite corner `v0+(1,1,1)` through 2 intermediate cube vertices, stepping
one axis at a time in the permutation's own order:

    perm (x,y,z): v0, v0+x, v0+x+y, v0+x+y+z
    perm (x,z,y): v0, v0+x, v0+x+z, v0+x+y+z
    perm (y,x,z): v0, v0+y, v0+x+y, v0+x+y+z
    perm (y,z,x): v0, v0+y, v0+y+z, v0+x+y+z
    perm (z,x,y): v0, v0+z, v0+x+z, v0+x+y+z
    perm (z,y,x): v0, v0+z, v0+y+z, v0+x+y+z

Each tet has volume exactly `1/6` of the cube in the undisplaced limit (T6's own gate); the 6 tets
tile the cube exactly, no gaps or overlaps, standard Kuhn triangulation -- verified against this
project's own analytic expectation in `tessellation_gates.py`.
"""
import gc

import numpy as onp
import jax
import jax.numpy as jnp

# (dx, dy, dz) unit steps
_EX, _EY, _EZ = onp.array([1, 0, 0]), onp.array([0, 1, 0]), onp.array([0, 0, 1])

# Each row: (v0_offset, v1_offset, v2_offset, v3_offset), all relative to the cube's own corner.
# HANDEDNESS, found and fixed by T2's own gate (TESSELATION_RESULTS.md has the full account):
# `det[v1-v0, v2-v0, v3-v0]` is NOT positive for all 6 axis-permutations under the naive
# "walk v0->v1->v2->v3" ordering -- 3 of the 6 permutations of (x,y,z) are ODD (one transposition
# from the identity: x<->y, y<->z, or x<->z) and give a NEGATIVE determinant with that ordering,
# while the other 3 (identity + the two 3-cycles) are EVEN and give positive. Fixed by swapping
# v1 and v2 for exactly the 3 odd permutations (any single vertex transposition flips the sign
# back) -- verified directly, per-permutation, before trusting the table (T2 gate).
TET_OFFSETS = onp.array([
    [(0, 0, 0), _EX, _EX + _EY, _EX + _EY + _EZ],                    # (x,y,z) -- even
    [(0, 0, 0), _EX + _EZ, _EX, _EX + _EY + _EZ],                    # (x,z,y) -- odd, v1/v2 swapped
    [(0, 0, 0), _EX + _EY, _EY, _EX + _EY + _EZ],                    # (y,x,z) -- odd, v1/v2 swapped
    [(0, 0, 0), _EY, _EY + _EZ, _EX + _EY + _EZ],                    # (y,z,x) -- even
    [(0, 0, 0), _EZ, _EX + _EZ, _EX + _EY + _EZ],                    # (z,x,y) -- even
    [(0, 0, 0), _EY + _EZ, _EZ, _EX + _EY + _EZ],                    # (z,y,x) -- odd, v1/v2 swapped
], dtype=onp.int32)   # shape (6, 4, 3)

N_TETS_PER_CUBE = 6


def _roll_offset(x_grid, offset):
    """x_grid: (res,res,res,3). offset: (3,) integer Lagrangian shift. Returns x_grid shifted so
    that result[i,j,k] = x_grid[(i,j,k)+offset] -- matches `short_range_lagrangian.py`'s own
    `jnp.roll(a, shift=-s)[q] = a[q+s]` convention exactly, same sign discipline."""
    ox, oy, oz = int(offset[0]), int(offset[1]), int(offset[2])
    return jnp.roll(x_grid, shift=(-ox, -oy, -oz), axis=(0, 1, 2))


def tet_vertices(x_grid, tet_idx):
    """Returns the 4 vertex-position arrays (each (res,res,res,3)) for tet `tet_idx` (0-5) of
    EVERY cube in the grid simultaneously -- the whole point of the roll-based access pattern."""
    offsets = TET_OFFSETS[tet_idx]
    return tuple(_roll_offset(x_grid, offsets[v]) for v in range(4))


def signed_volume(x0, x1, x2, x3, boxsize):
    """V = det[x1-x0, x2-x0, x3-x0] / 6, explicit cofactor expansion (NOT jnp.linalg.det -- this
    project has hit cuSolver batched-linalg autotuning failures twice on (res,res,res,3,3)-shaped
    arrays; reusing `mm_hessian_operator.triad_to_Js_K`'s own elementwise cofactor formula
    directly). Minimum-image wrapped (T.3's own explicit warning -- this exact omission already
    bit the short-range stencil once)."""
    def wrap(d):
        return d - boxsize * jnp.round(d / boxsize)
    e1 = wrap(x1 - x0)
    e2 = wrap(x2 - x0)
    e3 = wrap(x3 - x0)
    a00, a01, a02 = e1[..., 0], e1[..., 1], e1[..., 2]
    a10, a11, a12 = e2[..., 0], e2[..., 1], e2[..., 2]
    a20, a21, a22 = e3[..., 0], e3[..., 1], e3[..., 2]
    det = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
          + a02 * (a10 * a21 - a11 * a20))
    return det / 6.0


# Barycentric quadrature points (weights sum to 1), keyed by n_q -- T.3's own table.
def barycentric_points(n_q):
    if n_q == 1:
        return onp.array([[0.25, 0.25, 0.25, 0.25]])
    if n_q == 4:
        # Degree-2, 4-point rule (Keast/Hammer): symmetric, exact for linear+quadratic fields.
        a, b = 0.5854101966249685, 0.1381966011250105   # a+3b=1
        return onp.array([
            [a, b, b, b], [b, a, b, b], [b, b, a, b], [b, b, b, a],
        ])
    if n_q == 8:
        # centroid + 4 vertices + 3 edge midpoints (v0-v1, v0-v2, v0-v3) -- T.3's own spec.
        pts = [[0.25, 0.25, 0.25, 0.25],
              [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
              [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
              [0.5, 0.5, 0.0, 0.0], [0.5, 0.0, 0.5, 0.0], [0.5, 0.0, 0.0, 0.5]]
        return onp.array(pts)
    raise ValueError(f"n_q={n_q} not in {{1,4,8}}")


def tessellation_deposit(x_grid, boxsize, res_pm, n_q, dtype_num=32, v_floor=None,
                         batch_size=None):
    """x_grid: (res_part,res_part,res_part,3) current Eulerian positions, indexed by Lagrangian
    grid position (same convention as the short-range stencil). Deposits every tet's mass through
    `scatter()`'s own `weight=` path (T.2's own "do not write a second scatter" instruction) at
    `n_q` fixed barycentric points per tet, `m_tet/n_q` each.

    Mass convention (explicit, per sec 4's "a calibrated table must carry its own axis and units
    convention" rule): each Lagrangian CUBE carries exactly the same mass as ONE particle in this
    project's own established CIC convention (`scatter()`'s `weight=1` per particle, `rho_bar =
    n_part_tot/res_pm^3`) -- i.e. `m_cube=1.0` in these units, split six ways: `m_tet =
    1/N_TETS_PER_CUBE`. `total_mass = res_part^3 * 1.0 = n_part_tot` exactly, matching CIC's own
    total mass for the SAME particle set (verified by gate T1, mass conservation).

    Returns (delta, |V|/dx_part^3 stats) -- the stats are the T.3-mandated stretched-tet-tail
    report, not a side effect to discard.
    """
    from discodj.core.scatter_and_gather import scatter
    dtype = getattr(jnp, f"float{dtype_num}")
    res_part = x_grid.shape[0]
    dx_part = boxsize / res_part
    m_cube = 1.0
    m_tet = m_cube / N_TETS_PER_CUBE
    bary = jnp.asarray(barycentric_points(n_q), dtype=dtype)   # (n_q, 4)
    weight_per_point = dtype(m_tet / n_q)

    mesh = jnp.zeros((res_pm,) * 3, dtype=dtype)
    all_abs_v_over_dxpart3 = []

    def _wrap(d):
        return d - boxsize * jnp.round(d / boxsize)

    for tet_idx in range(N_TETS_PER_CUBE):
        x0, x1, x2, x3 = tet_vertices(x_grid.astype(dtype), tet_idx)
        V = signed_volume(x0, x1, x2, x3, boxsize)
        absV = jnp.abs(V)
        if v_floor is not None:
            absV = jnp.maximum(absV, v_floor)
        all_abs_v_over_dxpart3.append(absV.reshape(-1) / dx_part ** 3)
        del V, absV

        # Barycentric combinations must be taken in a MINIMUM-IMAGE frame relative to x0, not on
        # the raw (unwrapped) vertex positions -- a tet straddling the periodic boundary otherwise
        # gets a badly wrong centroid/quadrature position (found by T2's own undisplaced-grid gate:
        # `signed_volume` already minimum-image-wraps its OWN edge vectors and was unaffected, but
        # this barycentric combination was still using x1/x2/x3 raw, silently corrupting exactly
        # the boundary-straddling tets' own deposit position -- same class of bug as the short-
        # range stencil's own minimum-image omission, just one level deeper in this module).
        x1r = x0 + _wrap(x1 - x0)
        x2r = x0 + _wrap(x2 - x0)
        x3r = x0 + _wrap(x3 - x0)
        del x1, x2, x3
        # Release everything above BEFORE the memory-hungry scatter call below -- at res_part=512+
        # this tet's own vertex/edge-vector temporaries plus x0/x1r/x2r/x3r plus x/pi/q_j/gp_j
        # already resident from the caller can otherwise leave DISCO-DJ's own internal scatter
        # scan without room for even its own small (sub-GB) chunk buffers (found empirically, see
        # TESSELATION_RESULTS.md).
        jax.block_until_ready((x0, x1r, x2r, x3r))
        gc.collect()

        for q in range(n_q):
            b0, b1, b2, b3 = bary[q]
            pos_q = (b0 * x0 + b1 * x1r + b2 * x2r + b3 * x3r)
            pos_q_wrapped = jnp.mod(pos_q, boxsize)
            pos_flat = pos_q_wrapped.reshape(-1, 3)
            n_this = pos_flat.shape[0]
            w = jnp.full((n_this, 1), weight_per_point, dtype=dtype)
            if batch_size is None or batch_size >= n_this:
                mesh = scatter(mesh, pos_flat, n_this, res_pm, boxsize, dtype_num=dtype_num,
                              worder=2, weight=w)
            else:
                for lo in range(0, n_this, batch_size):
                    hi = min(lo + batch_size, n_this)
                    mesh = scatter(mesh, pos_flat[lo:hi], hi - lo, res_pm, boxsize,
                                  dtype_num=dtype_num, worder=2, weight=w[lo:hi])
            del pos_q, pos_q_wrapped, pos_flat, w

        # Force this tet's own ~6 vertex/edge-vector temporaries (each res_part^3*3*4 bytes) to
        # actually release before starting the next tet, rather than trusting JAX's async
        # dispatch + Python refcounting to free them promptly on its own -- found empirically to
        # matter at res_part=512+ (TESSELATION_RESULTS.md: a reproducible OOM at exactly this
        # loop's first `jnp.roll`, on an otherwise-idle 40GB GPU, went away once this was added).
        del x0, x1r, x2r, x3r
        jax.block_until_ready(mesh)
        gc.collect()

    total_mass = (res_part ** 3) * m_cube   # == n_part_tot in this project's own unit-mass convention
    rho_bar_mesh = total_mass / (res_pm ** 3)
    delta = mesh / rho_bar_mesh - 1.0
    return delta, jnp.concatenate(all_abs_v_over_dxpart3)
