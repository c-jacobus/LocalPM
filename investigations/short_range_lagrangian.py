"""SHORT_RANGE_LAGRANGIAN_STENCIL.md sec 6: the stencil kernel + short-range force. A static
Lagrangian stencil (particle `(i,j,k)`'s neighbour at offset `s` is particle `(i,j,k)+s`,
computable from the index, never stored) that ADDITIVELY corrects the existing PM pair force for
stencil pairs only (sec 3(b) -- "leave the mesh channel exactly as it is"):

    Delta_F(r) = F_exact(r) - F_PM_pair(r),  tapered to 0 at r_taper

`Delta_F` is measured, not derived (`pm_pair_force_calibration.py`'s own cached table).
Softening `eps=0.05` Mpc/h (Quijote's own `SofteningHalo`, sec 3.2) is baked into `F_exact` at
calibration time, not re-applied here -- `Delta_F(r)` already reflects it.

Momentum conservation is exact BY CONSTRUCTION (sec 3.3): loop over the FULL symmetric offset
set (`s` and `-s` both present, since the cube `[-w,w]^3 \\ {0}` is symmetric under negation);
each unordered pair `{q, q+s}` contributes `+Delta_F(r)*u` to `F_short[q]` (via offset `+s` from
q) and `-Delta_F(r)*u` to `F_short[q+s]` (via offset `-s` from q+s, same `r`, opposite direction
`u`) -- summing over the WHOLE grid, every pair's two contributions cancel exactly, giving
`sum_q F_short[q] = 0` to floating-point precision with no special-casing needed.

`r2 = |dx|^2 + eps^2` is used everywhere sqrt is needed (sec 3.2's own critical warning: never
`sqrt` a quantity that can be zero -- `r2 >= eps^2 > 0` strictly, so `sqrt(r2)` is always safe,
even for a deliberately-coincident pair, which is exactly SR4's own gate).
"""
import json
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")

EPS_SOFT = 0.05
R_TAPER_MULT = 4.0


def load_delta_f_table(dx_mesh, r_taper_mult=R_TAPER_MULT, eps_soft=EPS_SOFT, n_low_r=12,
                       calib_path=None):
    """Loads the calibrated Delta_F(r) table and returns (r_grid, delta_f_tapered, r_taper) as
    plain numpy arrays -- constants to be closed over by the JAX force function, not traced.

    Two real bugs, found by a domain-expert critique of SR8's own decisive-negative result and
    confirmed directly (not just argued) before fixing, are corrected here (STENCIL_RESULTS.md
    has the full account):

    (1) `eps_soft` is now a genuine parameter, not baked into the cached JSON's own
    `Delta_F_raw` (measured once at `eps=0.05`). `F_PM_pair(r)` is a property of the MESH alone
    (independent of the softening chosen for the correction target) and is reused unchanged from
    the cache; `F_exact(r) = -Gm*r/(r^2+eps_soft^2)^1.5` is recomputed fresh here for whatever
    `eps_soft` is requested, so an `eps_soft` sweep needs no new mesh measurements at all.

    (2) The OLD code prepended a single `r=0` point with `Delta_F(0) := Delta_F(r_arr.min())`
    -- a CONSTANT clamp for every `r` below the smallest measured point (`r_arr.min() ~
    0.1*dx_mesh`). This is wrong, and matters: `short_range_force`'s own lookup key is
    `sqrt(dx_vec^2+eps_soft^2)`, which for a numerically-coincident pair (`dx_vec=0`) evaluates
    to exactly `eps_soft` -- for the ORIGINAL `eps_soft=0.05` (< `r_arr.min()~0.0977`), EVERY
    close encounter with raw separation up to `~0.084` Mpc/h fell inside this clamp and got the
    SAME erroneous large value (`~-42`) instead of the true, much smaller `Delta_F` a coincident
    pair should feel (`F_exact(0)=0` exactly, by construction of the softened Plummer form, so
    `Delta_F(0) = -F_PM_pair(0)`, a small number, not a clamp of the r=r_arr.min() point).
    Fixed by ANALYTICALLY extending `Delta_F` down to r=0 using the known closed form for
    `F_exact` (valid at any r, not just the measured grid) combined with `F_PM_pair` held at its
    own smallest-measured value (justified directly by the data: `F_PM_pair` varies slowly and
    smoothly near r_arr.min() -- `-0.0448` at `r=0.0977` vs `-0.0513` at `r=0.1120`, an 8th of
    `F_exact`'s own swing over the same interval -- so treating it as locally constant down to
    r=0 is a small, bounded approximation, not a guess pulled from nowhere).

    `calib_path` (new): `F_PM_pair(r)` is a property of the MESH discretization at whatever
    `dx_mesh` it was measured at -- reusing one resolution's own calibration file at a DIFFERENT
    `dx_mesh` (e.g. the res_pm=1024 file at res_pm=256's own 4x-coarser mesh) is the same class
    of error this project's CLAUDE.md already flags for `refit_composite_ratio`'s own absolute
    `k_lo`/`k_hi` mis-scaling at a different config -- confirmed directly to hurt, not just
    theorized (STENCIL_RESULTS.md's mesh-resolution-sweep section). Pass the resolution-specific
    file (`pm_pair_force_calibration_multires.calibrate_for_res_pm`'s own output) for any
    `dx_mesh` other than the default RES_PM=1024 one this module's own default file was built at.
    """
    path = calib_path if calib_path is not None else CACHE_DIR / "pm_pair_force_calibration.json"
    with open(path) as f:
        calib = json.load(f)
    gm_eff = calib["gm_effective"]
    rows = calib["rows"]
    r_arr = onp.array([row["r"] for row in rows])
    f_pm_arr = onp.array([row["F_PM_pair"] for row in rows])
    order = onp.argsort(r_arr)
    r_arr, f_pm_arr = r_arr[order], f_pm_arr[order]

    def f_exact_fn(r):
        return -gm_eff * r / (r ** 2 + eps_soft ** 2) ** 1.5

    delta_f_raw = f_exact_fn(r_arr) - f_pm_arr   # recomputed fresh at the REQUESTED eps_soft

    r_taper = r_taper_mult * dx_mesh
    taper = onp.clip(1.0 - r_arr / r_taper, 0.0, 1.0) ** 2
    delta_f_tapered = delta_f_raw * taper

    # Analytic low-r extension: r in [0, r_arr.min()), F_PM_pair held at its smallest-measured
    # value (locally-constant approximation, justified above), F_exact from the exact formula.
    r_low = onp.linspace(0.0, r_arr[0], n_low_r, endpoint=False)
    delta_f_low = f_exact_fn(r_low) - f_pm_arr[0]

    r_arr_ext = onp.concatenate([r_low, r_arr, [r_taper, r_taper * 10]])
    delta_f_ext = onp.concatenate([delta_f_low, delta_f_tapered, [0.0, 0.0]])
    return r_arr_ext, delta_f_ext, r_taper, calib


def offsets_for_width(w):
    """All (sx,sy,sz) in [-w,w]^3 except (0,0,0) -- the FULL symmetric offset set, sec 3.3.

    dtype is explicitly int32, NOT numpy's platform-default int64 (found and fixed this session,
    halo-collapse investigation): `jnp.roll`'s dynamic `shift` argument, when int64, triggers a
    reproducible `CUDA_ERROR_ILLEGAL_ADDRESS` inside a `jax.lax.scan` on this node's jax/CUDA-
    driver combination (jax 0.9.0) -- confirmed via a minimal repro isolating dtype as the sole
    variable (int32 offsets: correct result; int64 offsets, otherwise byte-identical: illegal
    memory access, reproducible on 3 different GPUs). Not a logic bug in the stencil itself --
    likely a jax-version regression since this function's own earlier validated production runs
    (STENCIL_RESULTS.md). int32 is more than sufficient range for any offset used in this project
    (|w| <= 6 everywhere)."""
    rng = onp.arange(-w, w + 1)
    sx, sy, sz = onp.meshgrid(rng, rng, rng, indexing="ij")
    offsets = onp.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=-1).astype(onp.int32)
    offsets = offsets[onp.any(offsets != 0, axis=-1)]
    return offsets   # shape (n_offsets, 3), n_offsets = (2w+1)^3 - 1, dtype int32


NUMERICAL_FLOOR = 1e-4   # Mpc/h -- gradient-safety only, NOT a physical softening (see below)


def short_range_force(x_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext, eps=NUMERICAL_FLOOR,
                       unroll=1):
    """x_grid: (res,res,res,3) Eulerian positions, indexed by their OWN Lagrangian grid position
    (this is the whole point -- the offset structure is defined on this index, not on current
    Eulerian position). Returns F_short_grid, same shape, the additive short-range correction.

    Implemented as a `jax.lax.scan` over the (static-length) offset list, per sec 1.2's own
    "scan over offsets, accumulating the force with the shifted position array as the only
    per-offset read" -- static shapes throughout, no data-dependent control flow.

    `unroll` default is 1, NOT this project's own usual `field_subcycle`-style 8: a dedicated
    ablation (STENCIL_RESULTS.md, SR7 cost-optimization pass) found unroll=8's ~13% single-config
    speedup does NOT survive under realistic conditions (a shared-process, multi-w sweep, the way
    SR7/SR8 actually run) -- there it measured 2-5% *slower* than unroll=1 at every w, while also
    costing real extra live-buffer memory (unroll=16 OOMs outright at production res_pm=1024).
    dtype (float32 vs float64) is the real, reproducible lever (~25% faster, both measurement
    conditions agree) -- left to the caller via `x_grid.dtype`, matching this project's own
    "float32 for production/timing, float64 for gates" convention rather than hardcoded here.

    `eps` here is a PURE NUMERICAL floor (default `1e-4` Mpc/h, far below any physical scale in
    this problem) -- NOT the physical softening. A real bug (found via domain-expert critique of
    SR8's own negative result, STENCIL_RESULTS.md has the full account): the FIRST version used
    `eps=EPS_SOFT=0.05` (the PHYSICAL softening) here as the table-lookup key
    (`r=sqrt(dx_vec^2+eps^2)`), while `load_delta_f_table`'s own calibration used RAW separation
    (no eps added) as the table's r-axis -- a genuine convention mismatch, not just a rounding
    difference: for any raw separation below `sqrt(r_arr.min()^2-eps^2)~0.084` Mpc/h, the lookup
    key never dropped below `r_arr.min()`, so EVERY close encounter in that entire range read the
    SAME large near-r_arr.min() table value instead of the true, much smaller near-r=0 one.
    Softening is now applied ONCE, correctly, inside `load_delta_f_table`'s own `F_exact`
    recomputation (baked into the table's VALUES, as a function of the RAW r used here) --
    this function only needs a tiny numerical floor to keep `sqrt` and the division below
    gradient-safe, never a physical softening scale.
    """
    offsets = jnp.asarray(offsets_for_width(w))
    r_arr_ext = jnp.asarray(r_arr_ext, dtype=x_grid.dtype)
    delta_f_ext = jnp.asarray(delta_f_ext, dtype=x_grid.dtype)
    boxsize = jnp.asarray(boxsize, dtype=x_grid.dtype)
    eps = jnp.asarray(eps, dtype=x_grid.dtype)

    def body(acc, s):
        x_shifted = jnp.roll(x_grid, shift=(-s[0], -s[1], -s[2]), axis=(0, 1, 2))
        dx_vec = x_shifted - x_grid
        dx_vec = dx_vec - boxsize * jnp.round(dx_vec / boxsize)     # periodic minimum image
        r2 = jnp.sum(dx_vec ** 2, axis=-1) + eps ** 2
        r = jnp.sqrt(r2)                                            # always safe: r2 >= eps^2 > 0
        delta_f_val = jnp.interp(r, r_arr_ext, delta_f_ext)
        # SIGN, derived from `pm_pair_force_calibration.measure_pair_force_at_r`'s own
        # convention (STENCIL_RESULTS.md has the full derivation): that script measures
        # `f_radial = dot(acc_on_B, direction)` with `direction = (pos_B-pos_A)/r` (A=source,
        # B=the particle whose acceleration is measured) -- algebraically `acc_B = f_radial *
        # direction`. Here "self" (`x_grid`) plays B and "neighbor" (`x_shifted`) plays A, so
        # `direction = (x_grid - x_shifted)/r = -dx_vec/r`, giving
        # `acc_self = delta_f_val * (-dx_vec/r) = -delta_f_val * dx_vec/r`.
        # A first version omitted the minus sign -- caught by SR8's own production sweep
        # showing the high-k deficit WORSENING monotonically with `w` (the calibrated
        # Delta_F is negative/more-attractive at small r; the unnegated form pushed particles
        # APART instead of together, suppressing exactly the small-scale power this scheme
        # exists to restore). None of SR2-SR6 can catch an overall sign flip -- momentum
        # conservation, reversibility, NaN-safety, and the zero-limit are all sign-independent.
        contrib = -delta_f_val[..., None] * (dx_vec / r[..., None])
        return acc + contrib, None

    F_short_grid, _ = jax.lax.scan(body, jnp.zeros_like(x_grid), offsets, unroll=unroll)
    return F_short_grid
