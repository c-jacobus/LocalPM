"""Quick, decisive check before scoping any larger field_subcycle investigation: `hyperbolic.
step`'s own `_project_zero_mode(delta_res)` (a full-mesh `jnp.mean` reduction + subtraction) runs
on EVERY substep inside `field_subcycle`'s `jax.lax.scan`, even though `delta_res` is a scan-
invariant constant (frozen for the whole field_subcycle call, per its own docstring) -- the SAME
mean gets recomputed `m` times instead of once. Does XLA's own scan lowering already hoist this
loop-invariant reduction automatically, or is it a real, currently-paid cost? Tests a hand-hoisted
duplicate of `field_subcycle` (project delta_res ONCE, before the scan, then call a duplicate of
`hyperbolic.step` that skips the internal projection) against the original, at production
resolution, with an exact correctness check first (this is a pure algebraic no-op -- delta_res
never changes, so projecting it once outside the loop must give bit-identical results to
projecting it inside the loop every time; any nonzero difference is a bug, not an approximation).
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import hyperbolic, driver
from hyppm.operators import apply_laplacian


def step_no_projection(phi, phi_prev, delta_res_projected, dx, deta, cs, tau, mu=0.0):
    """Exact duplicate of `hyperbolic.step`, with the (now redundant) internal
    `_project_zero_mode` call removed -- caller must pass an ALREADY-projected source."""
    lphi = apply_laplacian(phi, dx) - mu ** 2 * phi
    num = 2.0 * phi - (1.0 - 0.5 * tau * deta) * phi_prev + cs ** 2 * deta ** 2 * (lphi - delta_res_projected)
    phi_next = num / (1.0 + 0.5 * tau * deta)
    return phi_next, phi


def field_subcycle_hoisted(phi, phi_prev, delta_res, dx, deta, cs, tau, m):
    delta_res_projected = delta_res - jnp.mean(delta_res)  # ONCE, not m times

    def body(carry, _):
        a, b = carry
        return step_no_projection(a, b, delta_res_projected, dx, deta, cs, tau), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
    return phi, phi_prev


def main():
    RES_PM = 512
    onp.random.seed(0)
    phi = jnp.asarray(onp.random.randn(RES_PM, RES_PM, RES_PM))
    phi_prev = jnp.asarray(onp.random.randn(RES_PM, RES_PM, RES_PM))
    delta_res = jnp.asarray(onp.random.randn(RES_PM, RES_PM, RES_PM))
    dx, deta, cs, tau = 1.9531, 0.05, 1.0, 0.1
    M = 8148 // 6  # ~one BullFrog step's own share of the RES_PM=512 fiducial total (8148 substeps / 6 steps)

    print(f"=== Correctness: hoisted projection must match original EXACTLY (res_pm={RES_PM}, m={M}) ===")
    orig_jit = jax.jit(lambda p, pp: driver.field_subcycle(p, pp, delta_res, dx, deta, cs, tau, M))
    hoist_jit = jax.jit(lambda p, pp: field_subcycle_hoisted(p, pp, delta_res, dx, deta, cs, tau, M))

    phi_o, phi_prev_o = orig_jit(phi, phi_prev)
    phi_h, phi_prev_h = hoist_jit(phi, phi_prev)
    jax.block_until_ready((phi_o, phi_prev_o))
    jax.block_until_ready((phi_h, phi_prev_h))
    rel = float(jnp.linalg.norm(phi_h - phi_o) / jnp.linalg.norm(phi_o))
    print(f"  rel diff = {rel:.3e}")
    assert rel < 1e-13, "Hoisting changes the result -- NOT a pure no-op!"
    print("  PASS: exact match, as expected for a pure loop-invariant hoist.")

    print(f"\n=== Speed (warm, m={M} substeps at res_pm={RES_PM}) ===")
    t0 = time.time()
    for _ in range(3):
        phi_o, phi_prev_o = orig_jit(phi, phi_prev)
    jax.block_until_ready((phi_o, phi_prev_o))
    t_orig = (time.time() - t0) / 3

    t0 = time.time()
    for _ in range(3):
        phi_h, phi_prev_h = hoist_jit(phi, phi_prev)
    jax.block_until_ready((phi_h, phi_prev_h))
    t_hoist = (time.time() - t0) / 3

    print(f"  original (projects every substep):  {t_orig:.4f}s")
    print(f"  hoisted (projects once):            {t_hoist:.4f}s")
    print(f"  speedup: {t_orig/t_hoist:.3f}x")


if __name__ == "__main__":
    main()
