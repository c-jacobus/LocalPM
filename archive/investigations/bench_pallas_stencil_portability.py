"""Task step 5(d): does the SAME `block_n` that is (at best) competitive with the plain hoisted
scan at RES_PM=512 generalize to other resolutions this project actually uses (192, 384), or does
it need per-resolution retuning? Isolated `field_subcycle`-equivalent microbenchmark (same style as
`bench_pallas_stencil.py`), at m~500 substeps (arbitrary but fixed across resolutions, since this
question is about the RELATIVE ranking of block_n choices, not the absolute time).

Also relevant to portability: 192 and 384 are NOT powers of 2 (192=2^6*3, 384=2^7*3), unlike 512 --
this is exactly why `pallas_fused_stencil.py`'s own kernel design flattens to 1D and requires only
that `block_n` (a power of 2) divide `R**3` evenly, rather than requiring R itself (or R*R) to be a
power of 2 (which would fail outright at these resolutions -- see that module's own docstring).
This script also serves as a correctness check that the flattened design actually works at a
non-power-of-2 resolution at all, not just at R=512.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import driver
from run_no_split_field_subcycle_fast import field_subcycle_hoisted
from pallas_fused_stencil import field_subcycle_pallas


def bench_one(R, block_ns, M=500):
    print(f"\n=== R={R} (m={M}) ===")
    onp.random.seed(0)
    phi = jnp.asarray(onp.random.randn(R, R, R))
    phi_prev = jnp.asarray(onp.random.randn(R, R, R))
    delta_res = jnp.asarray(onp.random.randn(R, R, R))
    dx, deta, cs, tau = 1000.0 / R, 0.5 * (1000.0 / R), 1.0, 0.05

    orig_jit = jax.jit(lambda p, pp: driver.field_subcycle(p, pp, delta_res, dx, deta, cs, tau, M))
    phi_o, phi_prev_o = orig_jit(phi, phi_prev)
    jax.block_until_ready((phi_o, phi_prev_o))

    hoist_jit = jax.jit(lambda p, pp: field_subcycle_hoisted(p, pp, delta_res, dx, deta, cs, tau, M))
    phi_h, phi_prev_h = hoist_jit(phi, phi_prev)
    jax.block_until_ready((phi_h, phi_prev_h))
    rel_h = float(jnp.linalg.norm(phi_h - phi_o) / jnp.linalg.norm(phi_o))
    print(f"  hoisted (no pallas) correctness: rel diff = {rel_h:.3e}")

    def timeit(fn, reps=3):
        times = []
        for _ in range(reps):
            t0 = time.time()
            out = fn(phi, phi_prev)
            jax.block_until_ready(out)
            times.append(time.time() - t0)
        return min(times)

    t_hoist = timeit(hoist_jit)
    print(f"  hoisted (no pallas): {t_hoist:.4f}s  (baseline for this R)")

    results = {}
    for bn in block_ns:
        if (R ** 3) % bn != 0:
            print(f"  block_n={bn}: SKIPPED (does not divide R**3={R**3} evenly)")
            continue
        p_jit = jax.jit(lambda p, pp, bn=bn: field_subcycle_pallas(p, pp, delta_res, dx, deta, cs, tau, M, block_n=bn))
        phi_p, phi_prev_p = p_jit(phi, phi_prev)
        jax.block_until_ready((phi_p, phi_prev_p))
        rel_p = float(jnp.linalg.norm(phi_p - phi_o) / jnp.linalg.norm(phi_o))
        t_p = timeit(p_jit)
        ratio = t_hoist / t_p
        print(f"  pallas block_n={bn:6d}: rel diff={rel_p:.3e}  time={t_p:.4f}s  ratio_vs_hoisted={ratio:.3f}x")
        results[bn] = ratio
    return t_hoist, results


def main():
    block_ns = [64, 128, 512, 2048]
    all_results = {}
    for R in (192, 384, 512):
        t_hoist, results = bench_one(R, block_ns)
        all_results[R] = results

    print("\n=== Portability summary: ratio_vs_hoisted (>1.0 = pallas wins) by (R, block_n) ===")
    header = "R\\block_n".ljust(12) + "".join(f"{bn:>10d}" for bn in block_ns)
    print(header)
    for R, results in all_results.items():
        row = str(R).ljust(12)
        for bn in block_ns:
            v = results.get(bn)
            row += f"{v:>10.3f}" if v is not None else f"{'--':>10s}"
        print(row)

    print("\n  Does the block_n that's best at R=512 also help (or at least not hurt) at R=192/384? "
         "See the table -- a ratio near/below 1.0 at every entry means NO block_n choice at ANY "
         "resolution beats the plain (no-Pallas) hoisted scan, so there is no 'right' block_n to "
         "recommend in the first place, let alone a portable one.")


if __name__ == "__main__":
    main()
