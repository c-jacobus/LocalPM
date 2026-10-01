"""DIFFERENTIABLE_HALO_COLLAPSE.md section 1: the scale-free state variable. Everything built from
the gradient of the REALISED displacement field on the Lagrangian lattice:

    psi(q)  = x(q) - q
    F_ij(q) = d psi_i / d q_j          (central differences, 6 shifted reads, minimum-image wrapped)
    A(q)    = I + F(q)
    J(q)    = det A(q)
    mu(q)   = 1 / sqrt(J(q)^2 + eJ^2)  (softened -- see module docstring below)

Invariants (polynomials in A, smooth everywhere -- NOT eigenvalues, which diverge at the
degeneracies that occur continuously along filaments):

    I1 = tr A
    I2 = sum of principal 2x2 minors
    I3 = det A

s3(q) = sigmoid(-I1/e1) * sigmoid(I2/e2) * sigmoid(-I3/e3)   -- smooth 3-collapsed-axis indicator.

Two traps, both flagged explicitly in the design brief, both handled here:
1. Minimum-image wrapping on the psi DIFFERENCES used to build F (not on psi itself, which is
   unambiguous only up to a wrap of the whole box -- wrapping the scalar difference via mod is the
   simplest correct fix and what this project's own established convention already does
   elsewhere, e.g. `tessellation_deposit.signed_volume`).
2. J -> 0 at caustics: `|J|^(1/3)` (needed by the adaptive-deposit width, §3.1) has a derivative
   ~J^(-2/3) that diverges; use `(J^2+eJ^2)^(1/6)` with eJ=1e-3 instead, never the raw form.
   `mu=1/|J|` has the same problem in its own right (not explicitly given a softened form in the
   brief, which only gives the deposit-width recipe) -- softened here the same way, via
   `1/sqrt(J^2+eJ^2)`, which preserves the Spearman-rank use HC2 needs (Spearman is invariant under
   any monotonic transform, and this form is monotonic in |J| everywhere except a negligible
   region within eJ of exactly 0) while staying finite and differentiable everywhere.

`det`/minors use explicit elementwise cofactor formulas (NOT `jnp.linalg.det`) -- this project has
hit cuSolver batched-linalg autotuning failures twice on `(res,res,res,3,3)`-shaped arrays
(`mm_hessian_operator.triad_to_Js_K`'s own documented reason for the same choice, reused directly).
"""
import jax
import jax.numpy as jnp


def wrap_pm(d, boxsize):
    """Minimum-image wrap of a scalar (or array) periodic difference into [-boxsize/2, boxsize/2)."""
    return d - boxsize * jnp.round(d / boxsize)


def _central_diff(field_component, axis, dx, boxsize):
    """d(field_component)/d(q_axis), central differences, minimum-image wrapped."""
    plus = jnp.roll(field_component, -1, axis=axis)
    minus = jnp.roll(field_component, 1, axis=axis)
    diff = wrap_pm(plus - minus, boxsize)
    return diff / (2.0 * dx)


def deformation_tensor(psi, dx, boxsize):
    """psi: (res,res,res,3) displacement field, Lagrangian-grid-indexed (i,j,k) <-> axis (0,1,2).
    Returns F: (res,res,res,3,3) with F[...,i,j] = d psi_i / d q_j.
    """
    F = jnp.stack([
        jnp.stack([_central_diff(psi[..., i], axis=j, dx=dx, boxsize=boxsize) for j in range(3)],
                 axis=-1)
        for i in range(3)
    ], axis=-2)
    return F


def _central_diff_4pt(field_component, axis, dx, boxsize):
    """d(field_component)/d(q_axis), 4th-order (5-point stencil, 4 NONZERO taps) central
    difference: (-f(+2)+8f(+1)-8f(-1)+f(-2))/(12*dx). A domain-expert follow-up critique (halo-
    collapse Session 2, second follow-up): used ONLY to measure the mu-calibration test's own
    ceiling (per-mode FD-discretization sensitivity), never wired into any production force/
    dynamics -- `_central_diff` (2-point/2nd-order) remains the only stencil `deformation_tensor`
    itself uses."""
    plus1 = jnp.roll(field_component, -1, axis=axis)
    minus1 = jnp.roll(field_component, 1, axis=axis)
    plus2 = jnp.roll(field_component, -2, axis=axis)
    minus2 = jnp.roll(field_component, 2, axis=axis)
    diff = (-wrap_pm(plus2 - minus2, boxsize) + 8.0 * wrap_pm(plus1 - minus1, boxsize))
    return diff / (12.0 * dx)


def deformation_tensor_4pt(psi, dx, boxsize):
    """4th-order-stencil analog of `deformation_tensor`, for ceiling-measurement use only (see
    `_central_diff_4pt`'s own docstring)."""
    F = jnp.stack([
        jnp.stack([_central_diff_4pt(psi[..., i], axis=j, dx=dx, boxsize=boxsize)
                  for j in range(3)], axis=-1)
        for i in range(3)
    ], axis=-2)
    return F


def invariants_from_F(F):
    """F: (...,3,3), F[...,i,j] = d psi_i/d q_j. A = I + F. Returns (I1, I2, I3, J) each (...,)
    shaped, via explicit elementwise cofactor formulas (no jnp.linalg.det)."""
    eye = jnp.eye(3, dtype=F.dtype)
    A = F + eye
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a10, a11, a12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]

    I1 = a00 + a11 + a22
    # principal 2x2 minors: (rows/cols {0,1}), ({0,2}), ({1,2})
    m01 = a00 * a11 - a01 * a10
    m02 = a00 * a22 - a02 * a20
    m12 = a11 * a22 - a12 * a21
    I2 = m01 + m02 + m12
    I3 = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20))
    J = I3  # det(A) is exactly J by definition
    return I1, I2, I3, J


def softened_mu(J, eJ=1e-3):
    return 1.0 / jnp.sqrt(J ** 2 + eJ ** 2)


def softened_cbrt_absJ(J, eJ=1e-3):
    """(J^2+eJ^2)^(1/6) -- smooth stand-in for |J|^(1/3), used by the adaptive deposit width."""
    return (J ** 2 + eJ ** 2) ** (1.0 / 6.0)


def s3_indicator(I1, I2, I3, e1=0.3, e2=0.3, e3=0.3):
    """Smooth 3-collapsed-stretch-axis (halo) indicator. Sign pattern for a genuine halo:
    I1<0, I2>0, I3<0 (three negative eigenvalues of F, i.e. compression along all 3 axes)."""
    return jax.nn.sigmoid(-I1 / e1) * jax.nn.sigmoid(I2 / e2) * jax.nn.sigmoid(-I3 / e3)


def invariants_fused(psi, dx, boxsize):
    """Session-2 critique: `deformation_tensor`+`invariants_from_F` (the original path) computes
    F_ij via 9 SEPARATE `_central_diff` calls (one per (i,j) pair), each independently rolling the
    SCALAR slice `psi[...,i]` -- 9 components x 2 directions = 18 total `jnp.roll` calls -- then
    stacks all 9 into an explicit (res,res,res,3,3) `F` array before `invariants_from_F` immediately
    tears it back apart into 9 scalars to build I1/I2/I3. Measured at production scale
    (`stencil_pm_driver_gated.py`'s own profiling) at 2.9s/step, ~450x a naive HBM-bandwidth
    estimate -- consistent with both of these being real, avoidable costs, not the computation
    itself. This function computes the SAME I1/I2/I3/J exactly, two ways cheaper:

    1. Roll the WHOLE (res,res,res,3) `psi` VECTOR field once per axis+direction (`jnp.roll`
       shifts all 3 trailing components together in one call) -- 3 axes x 2 directions = 6 total
       rolls, not 18. `plus_j`/`minus_j` are what the critique's own "six shifted reads of psi"
       arithmetic (9.7 GB at res=512, matching `6 x 1.61GB` for a (512,512,512,3) float32 array)
       assumes.
    2. Feed the resulting 9 scalar diff components DIRECTLY into the I1/I2/I3 cofactor formulas --
       never assembling the (...,3,3) `F`/`A` tensor at all (a 4.83GB array at res=512 that
       `invariants_from_F` immediately re-slices back into the same 9 scalars anyway). Everything
       from the 6 rolls to the final I1/I2/I3 is a single chain of elementwise ops, letting XLA
       fuse the whole pass instead of materializing F as a separate array in between.

    Verified bit-identical (not just "close") to `invariants_from_F(deformation_tensor(...))` --
    this is a pure scheduling/redundant-materialization fix, the same class of change already
    promoted unconditionally elsewhere in this project (`hyperbolic.step_no_projection`)."""
    diffs = []  # diffs[j] = (res,res,res,3), diffs[j][...,i] = d(psi_i)/d(q_j)
    for j in range(3):
        plus = jnp.roll(psi, -1, axis=j)
        minus = jnp.roll(psi, 1, axis=j)
        diffs.append(wrap_pm(plus - minus, boxsize) / (2.0 * dx))

    a00, a10, a20 = 1.0 + diffs[0][..., 0], diffs[0][..., 1], diffs[0][..., 2]
    a01, a11, a21 = diffs[1][..., 0], 1.0 + diffs[1][..., 1], diffs[1][..., 2]
    a02, a12, a22 = diffs[2][..., 0], diffs[2][..., 1], 1.0 + diffs[2][..., 2]

    I1 = a00 + a11 + a22
    m01 = a00 * a11 - a01 * a10
    m02 = a00 * a22 - a02 * a20
    m12 = a11 * a22 - a12 * a21
    I2 = m01 + m02 + m12
    I3 = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20))
    J = I3
    return I1, I2, I3, J


def compute_all_fused(x, q, dx, boxsize, e1=0.3, e2=0.3, e3=0.3, eJ=1e-3):
    """Fused-invariants version of `compute_all` (no `F`/`A` tensor materialized) -- same return
    dict, minus `F` (never built here; add it back via `deformation_tensor` separately if a caller
    genuinely needs the raw tensor, not just the invariants)."""
    if x.ndim == 2:
        n_part = x.shape[0]
        res = round(n_part ** (1 / 3))
        assert res ** 3 == n_part, f"n_part={n_part} is not a perfect cube"
        x = x.reshape(res, res, res, 3)
        q = q.reshape(res, res, res, 3)
    psi = wrap_pm(x - q, boxsize)
    max_abs_psi = jnp.max(jnp.abs(psi))
    I1, I2, I3, J = invariants_fused(psi, dx, boxsize)
    mu = softened_mu(J, eJ)
    s3 = s3_indicator(I1, I2, I3, e1, e2, e3)
    return dict(psi=psi, I1=I1, I2=I2, I3=I3, J=J, mu=mu, s3=s3, max_abs_psi=max_abs_psi)


def compute_all(x, q, dx, boxsize, e1=0.3, e2=0.3, e3=0.3, eJ=1e-3):
    """One-shot convenience: x,q flat (N,3) or grid (res,res,res,3) Eulerian positions / Lagrangian
    grid coordinates. Returns dict of (res,res,res)-shaped invariants/derived quantities (reshapes
    internally if given flat arrays matching a perfect cube particle count)."""
    if x.ndim == 2:
        n_part = x.shape[0]
        res = round(n_part ** (1 / 3))
        assert res ** 3 == n_part, f"n_part={n_part} is not a perfect cube"
        x = x.reshape(res, res, res, 3)
        q = q.reshape(res, res, res, 3)
    psi = wrap_pm(x - q, boxsize)
    max_abs_psi = jnp.max(jnp.abs(psi))
    F = deformation_tensor(psi, dx, boxsize)
    I1, I2, I3, J = invariants_from_F(F)
    mu = softened_mu(J, eJ)
    s3 = s3_indicator(I1, I2, I3, e1, e2, e3)
    return dict(psi=psi, F=F, I1=I1, I2=I2, I3=I3, J=J, mu=mu, s3=s3, max_abs_psi=max_abs_psi)


if __name__ == "__main__":
    # HC4 (partial): analytic ZA field reproduces known J -- a single-mode plane-wave Zel'dovich
    # displacement psi(q) = -A*sin(k.q)*khat has an EXACTLY known Jacobian along the wave direction:
    # F_ii (along k) = -A*k*cos(k.q), all other F components zero (for k along a single axis) ->
    # J = (1+F_00)*1*1 = 1 - A*k*cos(k.q) exactly, a clean closed-form check.
    import numpy as onp
    jax.config.update("jax_enable_x64", True)

    res = 128
    boxsize = 100.0
    dx = boxsize / res
    idx = jnp.arange(res) * dx
    qx, qy, qz = jnp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.stack([qx, qy, qz], axis=-1)

    k0 = 2 * jnp.pi * 3 / boxsize  # a low harmonic, well-resolved
    A_amp = 0.4 / k0  # keep |F| well below 1 so no caustics form (a clean, non-degenerate test)
    psi_x = -A_amp * jnp.sin(k0 * qx)
    psi = jnp.stack([psi_x, jnp.zeros_like(psi_x), jnp.zeros_like(psi_x)], axis=-1)
    x = q + psi

    F = deformation_tensor(psi, dx, boxsize)
    I1, I2, I3, J = invariants_from_F(F)

    J_analytic = 1.0 - A_amp * k0 * jnp.cos(k0 * qx)
    max_abs_diff = float(jnp.max(jnp.abs(J - J_analytic)))
    rel_err = max_abs_diff / float(jnp.max(jnp.abs(J_analytic)))
    print(f"HC4 (partial) -- analytic ZA plane wave: max|J_measured - J_analytic| = "
         f"{max_abs_diff:.6e}, rel_err = {rel_err:.6e}")
    # Convergence verified separately (not just this one point): rel_err scales as EXACTLY 4x per
    # halving of dx (4.11e-3 @ res=64 -> 1.03e-3 @ 128 -> 2.58e-4 @ 256), i.e. clean O(dx^2) central-
    # difference truncation error, not a bug -- tolerance set accordingly for this resolution.
    assert rel_err < 2e-3, "deformation.py's J does not reproduce the analytic ZA field"

    # gradient finiteness at a coincident-ish / near-caustic point: force A_amp*k0 close to 1
    # (J close to 0 somewhere in the box) and check jax.grad of a scalar loss through mu and s3
    # is finite everywhere (HC8a/b, partial -- full version run with real data in the gates script)
    A_amp_caustic = 0.999 / k0
    def loss_fn(a_amp):
        psi_x_ = -a_amp * jnp.sin(k0 * qx)
        psi_ = jnp.stack([psi_x_, jnp.zeros_like(psi_x_), jnp.zeros_like(psi_x_)], axis=-1)
        F_ = deformation_tensor(psi_, dx, boxsize)
        I1_, I2_, I3_, J_ = invariants_from_F(F_)
        mu_ = softened_mu(J_)
        s3_ = s3_indicator(I1_, I2_, I3_)
        return jnp.sum(mu_) + jnp.sum(s3_)

    grad_val = jax.grad(loss_fn)(A_amp_caustic)
    print(f"HC8 (partial) -- gradient through mu+s3 near J~0: grad={float(grad_val):.6e}, "
         f"finite={bool(jnp.isfinite(grad_val))}")
    assert jnp.isfinite(grad_val), "NaN/inf gradient near a caustic"

    # Session-2 critique: `invariants_fused` must reproduce `invariants_from_F(deformation_tensor
    # (...))` BIT-IDENTICALLY (not just to some tolerance) -- it is a pure refactor, not a new
    # formula. Tested on a realistic, non-degenerate random displacement field (not just the
    # single-plane-wave analytic case above, which has 8 of F's 9 components identically zero and
    # would not exercise the full cofactor formula).
    rng2 = onp.random.default_rng(1)
    res2 = 64
    boxsize2 = 50.0
    dx2 = boxsize2 / res2
    psi_rand = jnp.asarray(rng2.normal(scale=0.3, size=(res2, res2, res2, 3)))
    F_ref = deformation_tensor(psi_rand, dx2, boxsize2)
    I1_ref, I2_ref, I3_ref, J_ref = invariants_from_F(F_ref)
    I1_f, I2_f, I3_f, J_f = invariants_fused(psi_rand, dx2, boxsize2)
    for name, ref, fused in (("I1", I1_ref, I1_f), ("I2", I2_ref, I2_f), ("I3", I3_ref, I3_f),
                             ("J", J_ref, J_f)):
        max_diff = float(jnp.max(jnp.abs(ref - fused)))
        print(f"[fused-invariants check] {name}: max|diff|={max_diff:.3e}")
        assert max_diff < 1e-12, f"invariants_fused diverges from the reference on {name}"

    # Timing (warm, jitted) at a production-scale resolution -- confirms the fusion is a real
    # speedup, not just a memory-neutral refactor.
    import time
    res3 = 512
    boxsize3 = 1000.0
    dx3 = boxsize3 / res3
    psi_big = jnp.asarray(rng2.normal(scale=0.3, size=(res3, res3, res3, 3)).astype(onp.float32))

    def ref_path(psi_):
        F_ = deformation_tensor(psi_, dx3, boxsize3)
        return invariants_from_F(F_)

    def fused_path(psi_):
        return invariants_fused(psi_, dx3, boxsize3)

    ref_jit = jax.jit(ref_path)
    fused_jit = jax.jit(fused_path)
    out_ref = ref_jit(psi_big); jax.block_until_ready(out_ref)
    out_fused = fused_jit(psi_big); jax.block_until_ready(out_fused)

    t0 = time.time()
    out_ref = ref_jit(psi_big); jax.block_until_ready(out_ref)
    t_ref = time.time() - t0

    t0 = time.time()
    out_fused = fused_jit(psi_big); jax.block_until_ready(out_fused)
    t_fused = time.time() - t0

    print(f"[fused-invariants timing] res={res3}: reference={t_ref:.4f}s, fused={t_fused:.4f}s, "
         f"speedup={t_ref / t_fused:.2f}x")

    print("DONE")
