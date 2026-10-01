"""Isolated microbenchmark of `pallas_fused_stencil.field_subcycle_pallas` vs the hoisted-
projection scan (`run_no_split_field_subcycle_fast.field_subcycle_hoisted`, unroll=1) vs the
original `driver.field_subcycle`, at R=512, m~1358 (one BullFrog step's own rough share of the
8148-substep RES_PM=512 fiducial total, same M used by `test_hoisted_zero_mode.py`) -- a `block_n`
sweep for the Pallas kernel, matching the house style of `bench_pallas_fused_gather.py`'s own
sweep (this project's own prior finding there: speed can be SHARPLY, non-monotonically
`block_n`-dependent, do not assume a default is good).
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import driver
from run_no_split_field_subcycle_fast import field_subcycle_hoisted
from pallas_fused_stencil import field_subcycle_pallas


def main():
    R = 512
    onp.random.seed(0)
    phi = jnp.asarray(onp.random.randn(R, R, R))
    phi_prev = jnp.asarray(onp.random.randn(R, R, R))
    delta_res = jnp.asarray(onp.random.randn(R, R, R))
    dx, deta, cs, tau = 1.9531, 0.05, 1.0, 0.1
    M = 8148 // 6

    print(f"=== Correctness (R={R}, m={M}) ===")
    orig_jit = jax.jit(lambda p, pp: driver.field_subcycle(p, pp, delta_res, dx, deta, cs, tau, M))
    phi_o, phi_prev_o = orig_jit(phi, phi_prev)
    jax.block_until_ready((phi_o, phi_prev_o))

    hoist_jit = jax.jit(lambda p, pp: field_subcycle_hoisted(p, pp, delta_res, dx, deta, cs, tau, M))
    phi_h, phi_prev_h = hoist_jit(phi, phi_prev)
    jax.block_until_ready((phi_h, phi_prev_h))
    rel_h = float(jnp.linalg.norm(phi_h - phi_o) / jnp.linalg.norm(phi_o))
    print(f"  hoisted (no pallas): rel diff = {rel_h:.3e}")

    # 131072 (and larger) triggers XLA's own "very slow compile" alarm for this kernel shape and
    # was dropped -- consistent with this project's other Pallas kernels (gather/scatter) already
    # finding SMALL block_n optimal, not large; not worth the multi-minute-per-config compile cost
    # to confirm large block_n is also slow to RUN, not just to compile.
    block_ns = [64, 128, 512, 2048, 8192, 32768]
    pallas_results = {}
    for bn in block_ns:
        p_jit = jax.jit(lambda p, pp, bn=bn: field_subcycle_pallas(p, pp, delta_res, dx, deta, cs, tau, M, block_n=bn))
        phi_p, phi_prev_p = p_jit(phi, phi_prev)
        jax.block_until_ready((phi_p, phi_prev_p))
        rel_p = float(jnp.linalg.norm(phi_p - phi_o) / jnp.linalg.norm(phi_o))
        print(f"  pallas block_n={bn:6d}: rel diff = {rel_p:.3e}")
        assert rel_p < 1e-9, f"Pallas stencil diverges at block_n={bn}!"
        pallas_results[bn] = p_jit

    print(f"\n=== Speed (warm, m={M} substeps at R={R}) ===")
    def timeit(fn, *args, reps=3):
        times = []
        for _ in range(reps):
            t0 = time.time()
            out = fn(*args)
            jax.block_until_ready(out)
            times.append(time.time() - t0)
        return min(times)

    t_orig = timeit(orig_jit, phi, phi_prev)
    t_hoist = timeit(hoist_jit, phi, phi_prev)
    print(f"  original (project every substep):    {t_orig:.4f}s")
    print(f"  hoisted (project once, no pallas):   {t_hoist:.4f}s   speedup over original: {t_orig/t_hoist:.3f}x")

    best_bn, best_t = None, None
    for bn in block_ns:
        t_p = timeit(pallas_results[bn], phi, phi_prev)
        print(f"  pallas block_n={bn:6d}:               {t_p:.4f}s   speedup over hoisted: {t_hoist/t_p:.3f}x   "
             f"speedup over original: {t_orig/t_p:.3f}x")
        if best_t is None or t_p < best_t:
            best_t, best_bn = t_p, bn

    print(f"\n  best pallas block_n={best_bn}: {best_t:.4f}s "
         f"(vs hoisted {t_hoist:.4f}s, vs original {t_orig:.4f}s)")


if __name__ == "__main__":
    main()
