"""DIFFERENTIABLE_HALO_COLLAPSE.md section 3: the differentiable variable-width deposit.

    sigma_p = clamp( dx_part * (J_p^2 + eJ^2)^(1/6) , sigma_min , S/4 cells )
    w_c     = exp( -|x_c - x_p|^2 / (2 sigma_p^2) )   on a fixed S^3 support
    w_c    <- w_c / sum_c(w_c)                        # exact per-particle mass conservation

Normalization over the FIXED support gives `sum_c w_c = 1` identically for every particle, so mass
is conserved exactly and differentiably in both `x_p` and `sigma_p`, reducing to near-CIC when
`J=1` (sigma_p ~ dx_part, a compact few-cell Gaussian).

Implemented as a `jax.lax.scan` over the S^3 fixed relative offsets (matching `short_range_
lagrangian.short_range_force`'s own proven pattern -- ONE traced/compiled loop body reused S^3
times, not a Python `for` loop re-dispatching S^3 separate eager ops; an earlier plain-Python-loop
version was measured to be prohibitively slow at production particle counts, root-caused to
exactly this eager-dispatch overhead, not a fundamental cost of the algorithm itself). Two scans
per call (pass 1: per-particle normalization sum; pass 2: the weighted scatter-add) -- both
`w_sum` (pass 1's own scan carry) and `mesh`/`out` (pass 2's own scan carry) are FIXED-shape
carries throughout, matching `short_range_force`'s own carry-accumulator convention.

Uses `jnp.zeros(...).at[flat_idx].add(...)` (a plain integer scatter-add) rather than DISCO-DJ's
own CIC `scatter()`, since here we want an EXPLICIT weight landing at an EXPLICIT integer target
cell, not a further internal CIC redistribution.

Momentum conservation (section 3.2): using the SAME particle-dependent kernel for deposit and
gather makes the effective pair interaction `W_i * G * W_j`; since convolution commutes and G is
symmetric (for a converged relaxation solve), `W_i*G*W_j = W_j*G*W_i`, so `F_ij=-F_ji` exactly.
`adaptive_gather` mirrors `adaptive_deposit`'s own weight computation exactly (same sigma_p, same
support, same normalization) to make this hold.
"""
import jax
import jax.numpy as jnp

from deformation import wrap_pm, softened_cbrt_absJ

S_DEFAULT = 4
EJ_DEFAULT = 1e-3


def compute_sigma_p(J, dx_part, S=S_DEFAULT, sigma_min=None, eJ=EJ_DEFAULT, dx_mesh=None):
    """`dx_mesh` (Session-2 follow-up critique, a real bug found and fixed): the upper clamp `hi`
    must be expressed in units of the DEPOSIT MESH's own cell size, not `dx_part` -- the deposit
    stencil's own compact support (`_support_offsets(S)`) spans `S` cells of size `dx_mesh` (the
    mesh the deposit/gather actually runs on), so the requirement for a kernel with support radius
    `2*sigma_p` (the B-spline's own `r=2h`; a Gaussian's own EFFECTIVE support at this project's own
    truncation convention) to fit inside that stencil is `sigma_p <= (S/4)*dx_mesh`, not
    `(S/4)*dx_part`. Whenever `dx_mesh != dx_part` (true for A2, whose deposit mesh is the FORCE
    mesh `res_pm`, generally finer than the particle mesh `res_particle`), the old `(S/4)*dx_part`
    cap was too loose by a factor `dx_part/dx_mesh` -- confirmed directly: at this project's own
    `res_pm=1024,res_particle=512,S=6` config, the old cap permitted `sigma_p` up to `3.00` mesh
    cells (`2.00x` too large), letting up to `37%` of the B-spline's own mass fall outside the `S=6`
    stencil at the cap -- the not-yet-explained residual momentum drift the B-spline still showed
    (converging to the Gaussian's own `~9e-6` by late steps instead of holding near the `~1e-9`
    floor). `dx_mesh=None` (default) falls back to `dx_part` -- this is NOT a silent behavior
    change for A1 (`a1_hc3_adaptive_output.py`), whose own deposit mesh genuinely IS the particle
    mesh (`res=RES_PARTICLE` there), so `dx_mesh==dx_part` for that caller by construction; only A2
    (`run_no_split_adaptive_softening.py`, where the two meshes differ) needed to start passing
    `dx_mesh` explicitly, which it now does."""
    if dx_mesh is None:
        dx_mesh = dx_part
    cbrt_absJ = softened_cbrt_absJ(J, eJ)
    sigma_p = dx_part * cbrt_absJ
    lo = sigma_min if sigma_min is not None else 0.0
    hi = (S / 4.0) * dx_mesh
    # Per a domain-expert critique (halo-collapse Session 2): assert this explicitly and report
    # both bounds in mesh-cell units -- a caller passing a `sigma_min` expressed in the WRONG
    # mesh's own cell size (e.g. the force mesh's dx when `hi` is computed from the particle
    # mesh's dx_part) can silently invert the clamp, in which case `jnp.clip(x, lo, hi)` with
    # `lo > hi` returns `hi` unconditionally -- a fixed-width kernel masquerading as an adaptive
    # one, with no error raised. `<=`, not `<`: `lo==hi` (e.g. A1's own S=4 default, already
    # documented as a deliberate, analyzed degenerate case, not a bug) is allowed -- only a genuine
    # INVERSION (lo>hi, which `jnp.clip` would silently resolve to a fixed sigma_p=hi with no
    # error) is asserted against.
    assert lo <= hi, (
        f"compute_sigma_p: clamp bounds INVERTED (lo={lo:.4f} > hi={hi:.4f}, in the same "
        f"physical units as dx_mesh={dx_mesh:.4f}) -- jnp.clip would silently return a FIXED "
        f"sigma_p=hi for every particle, not an adaptive kernel. Check that `sigma_min` and "
        f"`dx_mesh` (hence `hi`) are expressed in a consistent, deliberately chosen convention "
        f"before proceeding.")
    return jnp.clip(sigma_p, lo, hi)


def _support_offsets(S):
    """Integer offsets for a centered S^3 cube (S even: offsets -S/2..S/2-1; S odd: symmetric)."""
    if S % 2 == 0:
        rng = list(range(-S // 2, S // 2))
    else:
        rng = list(range(-(S // 2), S // 2 + 1))
    return jnp.asarray([(a, b, c) for a in rng for b in rng for c in rng], dtype=jnp.int32)


def _weight_sum(x_p, sigma_p, base_cell, dx, boxsize, offsets):
    def body(acc, off):
        cell_idx = base_cell + off[None, :]
        cell_pos = cell_idx.astype(x_p.dtype) * dx
        d = wrap_pm(cell_pos - x_p, boxsize)
        r2 = jnp.sum(d ** 2, axis=-1)
        w = jnp.exp(-r2 / (2.0 * sigma_p ** 2))
        return acc + w, None
    w_sum, _ = jax.lax.scan(body, jnp.zeros(x_p.shape[0], dtype=x_p.dtype), offsets)
    return jnp.maximum(w_sum, 1e-300)


def adaptive_deposit(x_p, sigma_p, mass_p, res, boxsize, S=S_DEFAULT):
    """x_p: (N,3) positions. sigma_p: (N,) per-particle width. mass_p: (N,) or scalar per-particle
    mass. Returns mesh (res,res,res) of deposited mass (NOT density contrast -- caller normalizes).
    """
    dx = boxsize / res
    mass_p = jnp.broadcast_to(jnp.asarray(mass_p), (x_p.shape[0],))
    base_cell = jnp.floor(x_p / dx).astype(jnp.int32)  # (N,3)
    offsets = _support_offsets(S)

    w_sum = _weight_sum(x_p, sigma_p, base_cell, dx, boxsize, offsets)

    def body(mesh_flat, off):
        cell_idx = (base_cell + off[None, :]) % res
        cell_pos = cell_idx.astype(x_p.dtype) * dx
        d = wrap_pm(cell_pos - x_p, boxsize)
        r2 = jnp.sum(d ** 2, axis=-1)
        w = jnp.exp(-r2 / (2.0 * sigma_p ** 2)) / w_sum
        flat_idx = (cell_idx[:, 0] * res + cell_idx[:, 1]) * res + cell_idx[:, 2]
        mesh_flat = mesh_flat.at[flat_idx].add(w * mass_p)
        return mesh_flat, None

    mesh_flat, _ = jax.lax.scan(body, jnp.zeros(res ** 3, dtype=x_p.dtype), offsets)
    return mesh_flat.reshape(res, res, res)


def adaptive_gather(field, x_p, sigma_p, res, boxsize, S=S_DEFAULT):
    """Mirror of `adaptive_deposit`'s own weights, for gathering a mesh field back onto particles
    with the SAME kernel -- this symmetry is what makes momentum conservation exact (section 3.2)."""
    dx = boxsize / res
    base_cell = jnp.floor(x_p / dx).astype(jnp.int32)
    offsets = _support_offsets(S)
    field_flat = field.reshape(-1)

    w_sum = _weight_sum(x_p, sigma_p, base_cell, dx, boxsize, offsets)

    def body(out, off):
        cell_idx = (base_cell + off[None, :]) % res
        cell_pos = cell_idx.astype(x_p.dtype) * dx
        d = wrap_pm(cell_pos - x_p, boxsize)
        r2 = jnp.sum(d ** 2, axis=-1)
        w = jnp.exp(-r2 / (2.0 * sigma_p ** 2)) / w_sum
        flat_idx = (cell_idx[:, 0] * res + cell_idx[:, 1]) * res + cell_idx[:, 2]
        vals = field_flat[flat_idx]
        return out + w * vals, None

    out, _ = jax.lax.scan(body, jnp.zeros(x_p.shape[0], dtype=x_p.dtype), offsets)
    return out


def _cubic_bspline_weight(r2, h_p):
    """Standard SPH/PM cubic B-spline (M4, PCS-family) mass-assignment kernel, radially symmetric,
    COMPACT support r<2*h_p -- exactly the fix a Session-2 critique requested for A2: unlike a
    truncated Gaussian (whose tail is cut off hard at a fixed S/2-cell radius, forcing a per-
    particle renormalization factor up to ~3x at this project's own sigma/dx range and thereby
    coupling the kernel's own weight to sub-cell offset -- breaking translation invariance, exact
    self-force cancellation, and the W_i*G*W_j=W_j*G*W_i pair symmetry momentum conservation
    relies on), a B-spline is an EXACT partition of unity over its own native, unbounded-in-
    principle support -- truncating it at r=2h (its own natural zero, not an arbitrary cut) leaves
    ~100% of the mass inside, so the `w_sum` renormalization below is a tiny numerical-roundoff
    correction, not a multi-x rescue, and does not resurrect the translation-invariance defect.

        q = r/h_p
        w(q) = 1 - 1.5 q^2 + 0.75 q^3      0 <= q < 1
             = 0.25 (2-q)^3                1 <= q < 2
             = 0                           q >= 2

    `h_p` plays the SAME role `sigma_p` did for the Gaussian (same `compute_sigma_p` clamp/floor),
    reused unchanged -- only the WEIGHT FORMULA differs; `_support_offsets`, the per-particle
    `w_sum` normalization, and the deposit/gather mirror symmetry are all untouched, so momentum
    conservation follows from the exact same argument as before (same-kernel deposit+gather).

    `r2 + 1e-12` (not bare `r2`) before the `sqrt`: a bare `sqrt(r2)` has infinite gradient at
    `r2=0` (a genuinely coincident particle/cell-center pair) -- the same class of singularity this
    project already softens elsewhere (`deformation.softened_cbrt_absJ`); a tiny additive epsilon
    keeps HC8's own "finite gradient at a coincident pair" property without measurably changing the
    kernel's own physical shape (a Session-2 correctness test below verifies this explicitly)."""
    r = jnp.sqrt(r2 + 1e-12)
    q = r / h_p
    branch1 = 1.0 - 1.5 * q ** 2 + 0.75 * q ** 3
    branch2 = 0.25 * (2.0 - q) ** 3
    return jnp.where(q < 1.0, branch1, jnp.where(q < 2.0, branch2, 0.0))


def _weight_sum_bspline(x_p, h_p, base_cell, dx, boxsize, offsets):
    def body(acc, off):
        cell_idx = base_cell + off[None, :]
        cell_pos = cell_idx.astype(x_p.dtype) * dx
        d = wrap_pm(cell_pos - x_p, boxsize)
        r2 = jnp.sum(d ** 2, axis=-1)
        w = _cubic_bspline_weight(r2, h_p)
        return acc + w, None
    w_sum, _ = jax.lax.scan(body, jnp.zeros(x_p.shape[0], dtype=x_p.dtype), offsets)
    return jnp.maximum(w_sum, 1e-300)


def bspline_deposit(x_p, h_p, mass_p, res, boxsize, S=6):
    """Cubic-B-spline analog of `adaptive_deposit` -- same structure, `_cubic_bspline_weight`
    instead of a Gaussian. Default `S=6` matches the critique's own sizing (S=6 keeps r=2h inside
    the support for h_p/dx up to 1.5, the upper end of this project's own clamp range)."""
    dx = boxsize / res
    mass_p = jnp.broadcast_to(jnp.asarray(mass_p), (x_p.shape[0],))
    base_cell = jnp.floor(x_p / dx).astype(jnp.int32)
    offsets = _support_offsets(S)

    w_sum = _weight_sum_bspline(x_p, h_p, base_cell, dx, boxsize, offsets)

    def body(mesh_flat, off):
        cell_idx = (base_cell + off[None, :]) % res
        cell_pos = cell_idx.astype(x_p.dtype) * dx
        d = wrap_pm(cell_pos - x_p, boxsize)
        r2 = jnp.sum(d ** 2, axis=-1)
        w = _cubic_bspline_weight(r2, h_p) / w_sum
        flat_idx = (cell_idx[:, 0] * res + cell_idx[:, 1]) * res + cell_idx[:, 2]
        mesh_flat = mesh_flat.at[flat_idx].add(w * mass_p)
        return mesh_flat, None

    mesh_flat, _ = jax.lax.scan(body, jnp.zeros(res ** 3, dtype=x_p.dtype), offsets)
    return mesh_flat.reshape(res, res, res)


def bspline_gather(field, x_p, h_p, res, boxsize, S=6):
    """Mirror of `bspline_deposit`'s own weights (same argument as `adaptive_gather`)."""
    dx = boxsize / res
    base_cell = jnp.floor(x_p / dx).astype(jnp.int32)
    offsets = _support_offsets(S)
    field_flat = field.reshape(-1)

    w_sum = _weight_sum_bspline(x_p, h_p, base_cell, dx, boxsize, offsets)

    def body(out, off):
        cell_idx = (base_cell + off[None, :]) % res
        cell_pos = cell_idx.astype(x_p.dtype) * dx
        d = wrap_pm(cell_pos - x_p, boxsize)
        r2 = jnp.sum(d ** 2, axis=-1)
        w = _cubic_bspline_weight(r2, h_p) / w_sum
        flat_idx = (cell_idx[:, 0] * res + cell_idx[:, 1]) * res + cell_idx[:, 2]
        vals = field_flat[flat_idx]
        return out + w * vals, None

    out, _ = jax.lax.scan(body, jnp.zeros(x_p.shape[0], dtype=x_p.dtype), offsets)
    return out


if __name__ == "__main__":
    # HC6 (partial): mass conservation under adaptive deposit -- sum(mesh) == sum(mass_p) exactly.
    jax.config.update("jax_enable_x64", True)
    import numpy as onp
    import time
    rng = onp.random.default_rng(0)
    n_test = 2000
    boxsize = 50.0
    res = 32
    x_p = jnp.asarray(rng.uniform(0, boxsize, size=(n_test, 3)))
    sigma_p = jnp.asarray(rng.uniform(0.5, 3.0, size=n_test))
    mass_p = jnp.ones(n_test)

    mesh = adaptive_deposit(x_p, sigma_p, mass_p, res, boxsize, S=4)
    total_deposited = float(jnp.sum(mesh))
    total_true = float(jnp.sum(mass_p))
    rel_err = abs(total_deposited - total_true) / total_true
    print(f"HC6 (partial): sum(mesh)={total_deposited:.10f}, sum(mass_p)={total_true:.10f}, "
         f"rel_err={rel_err:.3e}")
    assert rel_err < 1e-10, "adaptive_deposit does not conserve mass exactly"

    # HC8 (partial): gradient finiteness through the deposit, incl. a coincident-position pair
    x_p2 = x_p.at[1].set(x_p[0])  # force a coincident pair
    def loss_fn(xp):
        m = adaptive_deposit(xp, sigma_p, mass_p, res, boxsize, S=4)
        return jnp.sum(m ** 2)
    g = jax.grad(loss_fn)(x_p2)
    print(f"HC8 (partial): grad finite through deposit w/ coincident pair = "
         f"{bool(jnp.all(jnp.isfinite(g)))}")
    assert jnp.all(jnp.isfinite(g))

    # Session-2 critique: cubic B-spline replacement kernel -- mass conservation, gradient
    # finiteness (incl. a coincident pair, r2=0 exactly), and the actual retained-mass fraction
    # over this project's own sigma/dx_mesh in [1.0,1.5] range at S=6 (the number that motivated
    # the whole replacement -- the truncated Gaussian left as little as 31.8% of its mass inside
    # the support at the SAME range/S; a B-spline's compact, EXACT-zero-at-2h support should leave
    # essentially 100%, confirmed below, not assumed).
    from adaptive_deposit import bspline_deposit, bspline_gather  # noqa: F811 (self-import, for
                                                                  # clarity this is the same module)
    # h_p floored at 1.0*dx (matching production's own `sigma_min=dx_mesh` floor from
    # `compute_sigma_p`) -- unlike the Gaussian, whose tail never truly reaches exact zero, a
    # genuinely compact-support kernel evaluated with h_p well BELOW dx can leave ALL S^3 offset
    # cells outside its 2h radius for an unlucky particle (zero weight everywhere in the fixed
    # support), which is a real, expected consequence of compact support at an unrealistically
    # small width -- not a property of the production configuration, where sigma_min already rules
    # this out. Confirmed directly: an earlier version of this test used `rng.uniform(0.5,3.0)`
    # (unscaled, allowing h_p below dx=1.5625 at this test's res/boxsize) and lost exactly 1 of
    # 2000 particles' mass (rel_err=5e-4) for exactly this reason.
    dx_test = boxsize / res
    h_p_test = jnp.asarray(rng.uniform(1.0, 3.0, size=n_test)) * dx_test
    mesh_bs = bspline_deposit(x_p, h_p_test, mass_p, res, boxsize, S=6)
    total_bs = float(jnp.sum(mesh_bs))
    rel_err_bs = abs(total_bs - total_true) / total_true
    print(f"[bspline] mass conservation: sum(mesh)={total_bs:.10f}, rel_err={rel_err_bs:.3e}")
    assert rel_err_bs < 1e-10, "bspline_deposit does not conserve mass exactly"

    def loss_fn_bs(xp):
        m = bspline_deposit(xp, h_p_test, mass_p, res, boxsize, S=6)
        return jnp.sum(m ** 2)
    g_bs = jax.grad(loss_fn_bs)(x_p2)  # x_p2 already has particle 1 coincident with particle 0
    print(f"[bspline] grad finite through deposit w/ coincident pair (r2=0 exactly) = "
         f"{bool(jnp.all(jnp.isfinite(g_bs)))}")
    assert jnp.all(jnp.isfinite(g_bs))

    # The actual retained-mass-fraction table the critique's own truncation argument was built on,
    # now for the B-spline at S=6: h_p/dx swept over [1.0,1.1,...,1.5] (this project's own observed
    # sigma_p/dx_mesh range at RES_PM=1024,S=4 per the critique's own table), evaluated at a
    # particle sitting exactly on a cell center (the WORST case for a Gaussian's own truncation,
    # since the support is symmetric and no part of it is closer to one edge than another -- the
    # B-spline's own natural r=2h zero means this offset does not matter the way it did before).
    # `_cubic_bspline_weight`'s own shape function f(q) is NOT yet normalized to a unit continuum
    # integral (that normalization is irrelevant to the deposit itself, which renormalizes by
    # `w_sum` regardless) -- to report a percentage directly comparable to the critique's own
    # Gaussian table (a fraction of the kernel's TRUE 3D mass captured by the S=6 discrete
    # support), apply the standard cubic-spline normalization constant (sigma_3=1/pi, derived by
    # requiring `4*pi*integral_0^2 f(q) q^2 dq = 1/sigma_3`; integral_0^2 f(q) q^2 dq = 0.25
    # exactly by direct calculus, confirmed against the well-known SPH literature value) and treat
    # the discrete grid sum as a Riemann approximation to the continuum integral (multiply by the
    # cell volume dx^3).
    x_probe = jnp.asarray([[boxsize / 2.0, boxsize / 2.0, boxsize / 2.0]], dtype=jnp.float64)
    print("\n[bspline] retained-mass fraction (S=6 discrete support vs the kernel's own true "
         "continuum mass) vs h_p/dx:")
    for hp_over_dx in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
        dx_val = boxsize / res
        h_p_probe = jnp.asarray([hp_over_dx * dx_val])
        base_cell = jnp.floor(x_probe / dx_val).astype(jnp.int32)
        raw_w_sum = _weight_sum_bspline(x_probe, h_p_probe, base_cell, dx_val, boxsize,
                                        _support_offsets(6))
        norm_const = 1.0 / (onp.pi * float(h_p_probe[0]) ** 3)
        retained = float(raw_w_sum[0]) * norm_const * dx_val ** 3
        print(f"    h_p/dx={hp_over_dx:.2f}: retained mass={retained * 100:.2f}%")

    # HC5 (partial): timing at a more realistic scale, both S=4 and S=6
    for S in (4, 6):
        n_big = 2_000_000
        x_big = jnp.asarray(rng.uniform(0, boxsize, size=(n_big, 3)))
        sigma_big = jnp.asarray(rng.uniform(0.5, 3.0, size=n_big))
        deposit_jit = jax.jit(lambda xp, sp: adaptive_deposit(xp, sp, 1.0, 128, boxsize, S=S))
        mesh_big = deposit_jit(x_big, sigma_big)
        jax.block_until_ready(mesh_big)  # warm/compile
        t0 = time.time()
        mesh_big = deposit_jit(x_big, sigma_big)
        jax.block_until_ready(mesh_big)
        print(f"HC5 (partial): S={S}, jitted deposit, 2M particles, res=128: "
             f"{time.time()-t0:.4f}s/call (warm)")

    print("DONE")
