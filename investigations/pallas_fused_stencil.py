"""A hand-written Pallas-Triton kernel fusing the damped-leapfrog field substep
(`hyperbolic.step`'s own algebra: a 7-point Laplacian stencil + the leapfrog update) into ONE
kernel invocation, per this task's step 3 -- `field_subcycle` is now 99.7% of total wall time at
production resolution (`profile_no_split_components.py`), and this substep body is a much more
regular, embarrassingly-parallel access pattern than gather/scatter (every cell's update depends
only on its own 6 fixed-offset neighbors -- no data-dependent indexing, no atomics).

Design, chosen for PORTABILITY across this project's resolutions (192, 384, 512 -- only 512 is a
power of 2; 192=2^6*3, 384=2^7*3 are not), given the Pallas-Triton constraint already discovered
in this project's own gather/scatter kernels ("every live tensor inside a kernel body must have a
shape whose total SIZE is a power of 2"): flatten phi/phi_prev/delta_res to 1D (contiguous
C-order reshape of the (R,R,R) mesh, a no-op under XLA), and tile the FLATTENED array into
power-of-2-sized, contiguous blocks of BLOCK_N cells (BLOCK_N chosen as a power of 2 dividing
R**3 -- always possible here since R**3 = 2^(3*a) * m**3 for R = 2^a * m, and every resolution in
this project has a >= 6, i.e. R**3 has at least 2^18 as a power-of-2 factor). A design tiling
along one AXIS with a full (BLOCK_X, R, R) plane-shaped live tensor was considered and rejected:
for non-power-of-2 R (192, 384), R*R itself is not a power of 2, so that design would fail to
lower at those resolutions -- the flattened design is the only one of the two that generalizes.

Per-cell, the kernel computes the 6 periodic neighbor FLAT indices directly via integer div/mod
arithmetic (matching `jnp.roll(phi, +-1, axis)`'s own semantics exactly: `roll(phi,1,axis)[i] =
phi[i-1 mod R]` along that axis, `roll(phi,-1,axis)[i] = phi[i+1 mod R]`), then gathers phi at
those 6 indices (plus the center, at the SAME idx) from a `memory_space=pl.ANY`-resident phi ref
(the same "whole array left in HBM, indexed with a data-dependent index array" primitive this
project's own `pallas_fused_gather.py` already validated) -- never materializing 6 separate
rolled copies the way `operators.apply_laplacian`'s `jnp.roll`-based implementation does under
XLA's own lowering. `phi_prev` and the (already mean-projected) `delta_res` are read via ordinary
contiguous BlockSpec tiling (their access pattern is just the block's own center range, no
wraparound needed). Output is `phi_next` only (a full array); the caller does the trivial
"phi_prev <- phi" carry swap in plain JAX outside the kernel (negligible cost, no computation).

`mu` is hardcoded to 0.0 throughout (matching `field_subcycle`'s own only use of `hyperbolic.step`
-- mu is never passed by `field_subcycle`).
"""
import functools

import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl

__all__ = ["pallas_stencil_step", "field_subcycle_pallas"]


def _make_stencil_kernel(R, dx, deta, cs, tau):
    R = int(R)
    R2 = R * R
    N = R2 * R
    dx, deta, cs, tau = float(dx), float(deta), float(cs), float(tau)

    # phi_next = (E*phi + B*phi_prev + C*sum6 + D*delta) * Ddenom
    #   from: phi_next = [2 phi - (1-0.5 tau deta) phi_prev + cs^2 deta^2 (Lphi - delta)] / (1+0.5 tau deta)
    #   Lphi = (sum6 - 6*phi) / dx^2
    B = -(1.0 - 0.5 * tau * deta)
    C = (cs ** 2) * (deta ** 2) / (dx ** 2)
    D = -(cs ** 2) * (deta ** 2)
    E = 2.0 - 6.0 * C
    Ddenom = 1.0 / (1.0 + 0.5 * tau * deta)

    def kernel(phi_prev_ref, delta_ref, phi_any_ref, out_ref):
        block_n = phi_prev_ref.shape[0]
        i0 = pl.program_id(0) * block_n
        local = jax.lax.iota(jnp.int32, block_n)
        idx = i0 + local  # (block_n,) contiguous flat indices for this block

        # axis=2 (fastest, contiguous within a row of length R)
        row_start = idx - jnp.mod(idx, R)
        col = jnp.mod(idx, R)
        n_x0 = row_start + jnp.mod(col - 1, R)  # roll(phi,1,axis=2)[idx] = phi[idx_col-1 mod R]
        n_x1 = row_start + jnp.mod(col + 1, R)  # roll(phi,-1,axis=2)[idx] = phi[idx_col+1 mod R]

        # axis=1 (within a plane of R*R, row index)
        plane_start = idx - jnp.mod(idx, R2)
        within_plane = jnp.mod(idx, R2)
        row_in_plane = within_plane // R
        col_in_plane = jnp.mod(within_plane, R)
        n_y0 = plane_start + jnp.mod(row_in_plane - 1, R) * R + col_in_plane
        n_y1 = plane_start + jnp.mod(row_in_plane + 1, R) * R + col_in_plane

        # axis=0 (slowest, across whole N)
        cube = idx // R2
        rest = jnp.mod(idx, R2)
        n_z0 = jnp.mod(cube - 1, R) * R2 + rest
        n_z1 = jnp.mod(cube + 1, R) * R2 + rest

        phi_c = phi_any_ref[idx]
        sum6 = (phi_any_ref[n_x0] + phi_any_ref[n_x1] + phi_any_ref[n_y0] + phi_any_ref[n_y1] +
               phi_any_ref[n_z0] + phi_any_ref[n_z1])

        phi_prev = phi_prev_ref[...]
        delta = delta_ref[...]
        out_ref[...] = (E * phi_c + B * phi_prev + C * sum6 + D * delta) * Ddenom

    return kernel, N


@functools.lru_cache(maxsize=64)
def _build_pallas_stencil(R, dx, deta, cs, tau, block_n, dtype_str):
    dtype = getattr(jnp, dtype_str)
    kernel, N = _make_stencil_kernel(R, dx, deta, cs, tau)
    assert N % block_n == 0, f"block_n={block_n} must divide R**3={N} exactly"
    grid = (N // block_n,)

    def call(phi_flat, phi_prev_flat, delta_flat):
        return pl.pallas_call(
            kernel,
            grid=grid,
            in_specs=[
                pl.BlockSpec((block_n,), lambda i: (i,)),
                pl.BlockSpec((block_n,), lambda i: (i,)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((block_n,), lambda i: (i,)),
            out_shape=jax.ShapeDtypeStruct((N,), dtype),
            backend="triton",
        )(phi_prev_flat, delta_flat, phi_flat)

    return call


def pallas_stencil_step(phi, phi_prev, delta_res_projected, dx, deta, cs, tau, block_n=1024):
    """One fused-Pallas damped-leapfrog substep, mu=0.0 (field_subcycle's own only usage).

    :param phi, phi_prev: (R, R, R) arrays
    :param delta_res_projected: (R, R, R), ALREADY mean-projected (caller's responsibility --
        matches the hoisted-projection convention from step 1)
    :return: (phi_next, phi) -- same (phi_next, phi_m) convention as `hyperbolic.step`
    """
    R = phi.shape[0]
    dtype_str = "float64" if phi.dtype == jnp.float64 else "float32"
    call = _build_pallas_stencil(R, dx, deta, cs, tau, block_n, dtype_str)
    phi_flat = jnp.reshape(phi, (-1,))
    phi_prev_flat = jnp.reshape(phi_prev, (-1,))
    delta_flat = jnp.reshape(delta_res_projected, (-1,))
    phi_next_flat = call(phi_flat, phi_prev_flat, delta_flat)
    return jnp.reshape(phi_next_flat, phi.shape), phi


def field_subcycle_pallas(phi, phi_prev, delta_res, dx, deta, cs, tau, m, block_n=1024):
    """Pallas-kernel-based duplicate of `driver.field_subcycle` (forward-only, mu=0): hoists the
    mean-projection outside the scan (step 1's fix) AND replaces the per-substep stencil+leapfrog
    algebra with `pallas_stencil_step` (step 3)."""
    delta_res_projected = delta_res - jnp.mean(delta_res)

    def body(carry, _):
        a, b = carry
        return pallas_stencil_step(a, b, delta_res_projected, dx, deta, cs, tau, block_n=block_n), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
    return phi, phi_prev


if __name__ == "__main__":
    import time
    import numpy as onp

    jax.config.update("jax_enable_x64", True)

    from hyppm import driver

    print("=== Correctness: pallas_stencil_step vs hyperbolic.step (single substep, small R) ===")
    R = 16
    onp.random.seed(0)
    phi = jnp.asarray(onp.random.randn(R, R, R))
    phi_prev = jnp.asarray(onp.random.randn(R, R, R))
    delta_res = jnp.asarray(onp.random.randn(R, R, R))
    dx, deta, cs, tau = 3.14159, 0.037, 1.0, 0.11

    from hyppm import hyperbolic
    delta_proj = delta_res - jnp.mean(delta_res)
    phi_next_ref, phi_ref = hyperbolic.step(phi, phi_prev, delta_res, dx, deta, cs, tau)
    for block_n in (16, 64, 256, 1024, 4096):
        if R ** 3 % block_n != 0:
            continue
        phi_next_p, phi_p = pallas_stencil_step(phi, phi_prev, delta_proj, dx, deta, cs, tau, block_n=block_n)
        rel = float(jnp.linalg.norm(phi_next_p - phi_next_ref) / jnp.linalg.norm(phi_next_ref))
        print(f"  R={R} block_n={block_n}: rel diff = {rel:.3e}")
        assert rel < 1e-12, f"Pallas stencil kernel diverges from hyperbolic.step at block_n={block_n}!"
    print("  PASS at small scale.")

    print("\n=== Correctness at production-shaped m-substep chain, R=512 (still small block scan) ===")
    R = 512
    onp.random.seed(1)
    phi = jnp.asarray(onp.random.randn(R, R, R))
    phi_prev = jnp.asarray(onp.random.randn(R, R, R))
    delta_res = jnp.asarray(onp.random.randn(R, R, R))
    dx, deta, cs, tau = 1.9531, 0.05, 1.0, 0.1
    M = 20
    ref = jax.jit(lambda p, pp: driver.field_subcycle(p, pp, delta_res, dx, deta, cs, tau, M))
    phi_o, phi_prev_o = ref(phi, phi_prev)
    jax.block_until_ready((phi_o, phi_prev_o))
    for block_n in (256, 1024, 8192):
        fp = jax.jit(lambda p, pp, bn=block_n: field_subcycle_pallas(p, pp, delta_res, dx, deta, cs, tau, M, block_n=bn))
        phi_p, phi_prev_p = fp(phi, phi_prev)
        jax.block_until_ready((phi_p, phi_prev_p))
        rel = float(jnp.linalg.norm(phi_p - phi_o) / jnp.linalg.norm(phi_o))
        print(f"  R={R} m={M} block_n={block_n}: rel diff = {rel:.3e}")
        assert rel < 1e-10, f"Pallas field_subcycle diverges from driver.field_subcycle at block_n={block_n}!"
    print("  PASS at R=512.")
