"""Follow-up to test_fused_gather.py's own surprising discrepancy: a properly jax.jit-wrapped
scatter+gather call (idea #4/#5 style) measured 36.5ms for what profile_dynamics_breakdown.py's
own UN-jitted `six_step_scatter_gather` function implied was ~501ms/step (3.01s/6). Is this
because `driver.run_no_split`'s own outer BullFrog loop is NOT wrapped in `jax.jit` at all (a plain
Python `for` loop dispatching scatter/gather/field_subcycle EAGERLY every step), and JIT-wrapping
alone -- even with ZERO kernel fusion -- would already recover most of this gap? Tests directly:
same 6-step scatter+gather-only computation, WITH vs WITHOUT an explicit jax.jit wrapper around
the whole loop.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

RES_PM = 192
BOXSIZE = 1000.0
N_PART = 256 ** 3
N_P = 6


def six_step_scatter_gather(x, phi_dummy):
    shape = (RES_PM,) * 3
    for n in range(N_P):
        mesh0 = jnp.zeros(shape, dtype=jnp.float64)
        delta_actual = scatter(mesh0, x, N_PART, RES_PM, BOXSIZE, dtype_num=64, worder=2)
        A_mid = jnp.stack([gather(phi_dummy, x, n_part_tot=N_PART, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    return delta_actual, A_mid


def main():
    rng = onp.random.default_rng(0)
    x = jnp.asarray(rng.uniform(0, BOXSIZE, size=(N_PART, 3)))
    phi_dummy = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)

    print("=== (a) UN-jitted, plain Python loop (matches profile_dynamics_breakdown.py's own test) ===")
    out = six_step_scatter_gather(x, phi_dummy)
    jax.block_until_ready(out)
    t0 = time.time()
    out = six_step_scatter_gather(x, phi_dummy)
    jax.block_until_ready(out)
    t_eager = time.time() - t0
    print(f"  6-step scatter+gather, EAGER (no jit): {t_eager:.3f}s")

    print("\n=== (b) JIT-wrapped (same computation, one jax.jit around the whole 6-step loop) ===")
    f_jit = jax.jit(six_step_scatter_gather)
    out = f_jit(x, phi_dummy)
    jax.block_until_ready(out)
    t0 = time.time()
    out = f_jit(x, phi_dummy)
    jax.block_until_ready(out)
    t_jit = time.time() - t0
    print(f"  6-step scatter+gather, JIT-wrapped:     {t_jit:.3f}s  (speedup {t_eager/t_jit:.1f}x)")

    print(f"\n=== Verdict ===")
    print(f"  eager/un-jitted: {t_eager:.3f}s   jit-wrapped: {t_jit:.3f}s   "
         f"ratio: {t_eager/t_jit:.1f}x")
    print(f"  (if this ratio is large, driver.run_no_split's own lack of an outer jax.jit is a "
         f"much bigger, simpler lever than fusing the gather's 3 components)")


if __name__ == "__main__":
    main()
