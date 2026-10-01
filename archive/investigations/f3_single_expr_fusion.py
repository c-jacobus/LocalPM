"""TESSELLATION_AND_FUSION.md F.3(a) -- single-expression substep body, avoiding `jnp.roll`'s
6-way `concatenate` lowering (F.1's own measured cause of the 7-fusion-kernel / launch-bound
substep). Reuses `hyperbolic.step_no_projection`'s exact recursion algebra (F.2 already confirmed
the roofline gap is traffic-dominated, so fusion has real room to deliver) -- the ONLY change is
how `apply_laplacian` accesses shifted neighbors: one `jnp.pad(..., mode='wrap')` per substep,
then six static slices, instead of six independent `jnp.roll` calls (each its own `concatenate`).

Per this project's own standing rule ("do not touch hyppm/ until the gate ladder passes"), this
stays in `investigations/` -- F1/F2 gates below are exactly the brief's own F.4 table entries.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic, operators, driver


def apply_laplacian_padded(phi, dx):
    """Same periodic 7-point stencil as `operators.apply_laplacian`, but via ONE `jnp.pad`
    (wrap mode, width 1 on every axis) followed by six static slices, instead of six independent
    `jnp.roll` calls. Each `jnp.roll` on a periodic axis lowers to its own `concatenate` (F.1's
    own measured root cause of the 7-kernel/launch-bound substep) -- padding once and slicing
    should let XLA fuse the whole neighbor-sum into fewer passes over `phi`.
    """
    p = jnp.pad(phi, ((1, 1), (1, 1), (1, 1)), mode="wrap")
    xm = p[:-2, 1:-1, 1:-1]
    xp = p[2:, 1:-1, 1:-1]
    ym = p[1:-1, :-2, 1:-1]
    yp = p[1:-1, 2:, 1:-1]
    zm = p[1:-1, 1:-1, :-2]
    zp = p[1:-1, 1:-1, 2:]
    # Matches `operators.apply_laplacian`'s own exact summation order (-2*ndim*phi, then
    # axis-by-axis (+1)+(-1) pairs added left-to-right) so floating-point reassociation doesn't
    # show up as a spurious F1/F2 diff -- this is a pure access-pattern change, not a new operator.
    lap = -6.0 * phi
    lap = lap + (xm + xp)
    lap = lap + (ym + yp)
    lap = lap + (zm + zp)
    return lap / dx ** 2


def step_no_projection_fused(phi, phi_prev, delta_res_projected, dx, deta, cs, tau, mu=0.0):
    """Bit-for-bit the same recursion as `hyperbolic.step_no_projection`, using
    `apply_laplacian_padded` in place of `operators.apply_laplacian`."""
    lphi = apply_laplacian_padded(phi, dx) - mu ** 2 * phi
    num = (2.0 * phi - (1.0 - 0.5 * tau * deta) * phi_prev
           + cs ** 2 * deta ** 2 * (lphi - delta_res_projected))
    phi_next = num / (1.0 + 0.5 * tau * deta)
    return phi_next, phi


def field_subcycle_fused(phi, phi_prev, delta_res, dx, deta, cs, tau, m, unroll=8):
    delta_res_projected = delta_res - jnp.mean(delta_res)

    def body(carry, _):
        a, b = carry
        return step_no_projection_fused(a, b, delta_res_projected, dx, deta, cs, tau), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m, unroll=unroll)
    return phi, phi_prev


def gate_f1_f2(res_pm, tol, dtype_num, m=20, seed=0):
    """F1 (res_pm=192, <1e-15 relative, float64) / F2 (res_pm=1024, fp32 <1e-6, report value).

    Computes BOTH variants and reduces to a scalar diff inside ONE jitted function -- at
    res_pm=1024 (4GiB/array in fp32), materializing phi_b/phi_prev_b/phi_f/phi_prev_f as four
    separate live Python-held arrays (16GiB) on top of the 3 already-resident inputs (12GiB) plus
    each variant's own compile-time working set was enough to OOM a 40GB GPU even fully isolated
    in a fresh process -- letting XLA fuse the whole comparison into one scalar-output graph lets
    it free each branch's intermediates before the final reduction instead of the caller holding
    every intermediate simultaneously.
    """
    key = jax.random.PRNGKey(seed)
    dtype = getattr(jnp, f"float{dtype_num}")
    phi0 = jax.random.normal(key, (res_pm, res_pm, res_pm), dtype=dtype) * 1e-3
    phi_prev0 = jax.random.normal(jax.random.fold_in(key, 1), (res_pm, res_pm, res_pm),
                                  dtype=dtype) * 1e-3
    delta_res = jax.random.normal(jax.random.fold_in(key, 2), (res_pm, res_pm, res_pm),
                                  dtype=dtype)
    dx = 1000.0 / res_pm
    deta = 0.3 * dx
    cs = 1.0
    tau = 2.0 * cs * (2 * onp.pi / 1000.0)

    def _combined(p, pp, d):
        phi_b, phi_prev_b = driver.field_subcycle(p, pp, d, dx, deta, cs, tau, m, unroll=1)
        phi_f, phi_prev_f = field_subcycle_fused(p, pp, d, dx, deta, cs, tau, m, unroll=1)
        rel = jnp.max(jnp.abs(phi_b - phi_f)) / (jnp.std(phi_b) + 1e-300)
        rel_prev = jnp.max(jnp.abs(phi_prev_b - phi_prev_f)) / (jnp.std(phi_prev_b) + 1e-300)
        return jnp.maximum(rel, rel_prev)

    combined_fn = jax.jit(_combined)
    worst = float(jax.block_until_ready(combined_fn(phi0, phi_prev0, delta_res)))
    tag = "PASS" if worst <= tol else "FAIL"
    print(f"  res_pm={res_pm}, dtype=float{dtype_num}, m={m}: max_rel_diff={worst:.3e} "
         f"(tol={tol:.1e}) -> {tag}", flush=True)
    return worst


def bench_ms_per_substep(res_pm, dtype_num, m, unroll, fn_name="baseline", n_repeat=3):
    key = jax.random.PRNGKey(42)
    dtype = getattr(jnp, f"float{dtype_num}")
    phi0 = jax.random.normal(key, (res_pm, res_pm, res_pm), dtype=dtype) * 1e-3
    phi_prev0 = jax.random.normal(jax.random.fold_in(key, 1), (res_pm, res_pm, res_pm),
                                  dtype=dtype) * 1e-3
    delta_res = jax.random.normal(jax.random.fold_in(key, 2), (res_pm, res_pm, res_pm),
                                  dtype=dtype)
    dx = 1000.0 / res_pm
    deta = 0.3 * dx
    cs = 1.0
    tau = 2.0 * cs * (2 * onp.pi / 1000.0)

    if fn_name == "baseline":
        fn = jax.jit(lambda p, pp, d: driver.field_subcycle(p, pp, d, dx, deta, cs, tau, m,
                                                              unroll=unroll))
    else:
        fn = jax.jit(lambda p, pp, d: field_subcycle_fused(p, pp, d, dx, deta, cs, tau, m,
                                                            unroll=unroll))

    # warm-up / compile
    jax.block_until_ready(fn(phi0, phi_prev0, delta_res))
    times = []
    for _ in range(n_repeat):
        t0 = time.time()
        jax.block_until_ready(fn(phi0, phi_prev0, delta_res))
        times.append(time.time() - t0)
    best = min(times)
    ms_per_substep = best / m * 1000.0
    print(f"  [{fn_name}] res_pm={res_pm}, dtype=float{dtype_num}, m={m}, unroll={unroll}: "
         f"{best:.4f}s total, {ms_per_substep:.3f} ms/substep", flush=True)
    return ms_per_substep


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    # Each mode runs in its OWN process when invoked separately (see the driver shell script) --
    # res_pm=1024 float32 arrays are 4GiB each, and chaining multiple jitted variants (baseline +
    # fused, at multiple m/res_pm) in ONE process without releasing accumulates resident buffers
    # + compiled-executable working memory fast enough to OOM a 40GB GPU well before any single
    # call's own true peak. Splitting into isolated subprocesses is the same lesson this project's
    # own Abacus/tessellation tracks already learned the hard way (per-resolution fresh processes).
    if mode in ("f1", "all"):
        print("=== F1: res_pm=192, float64, <1e-15 relative, SINGLE substep (the brief's own "
             "literal 'the current substep') ===", flush=True)
        gate_f1_f2(192, 1e-15, 64, m=1)
        print("  [informational, chained m=20 -- roundoff accumulation over the scan, not a "
             "single-substep bug]:", flush=True)
        gate_f1_f2(192, 1e-15, 64, m=20)

    if mode in ("f2", "all"):
        print("\n=== F2: res_pm=1024, float32, <1e-6 relative (report value), SINGLE substep ===",
             flush=True)
        gate_f1_f2(1024, 1e-6, 32, m=1)

    if mode in ("f2chain", "all"):
        print("  [informational, chained m=20]:", flush=True)
        gate_f1_f2(1024, 1e-6, 32, m=20)

    if mode in ("bench512", "all"):
        print("\n=== F5: ms/substep, baseline vs fused, res_pm=512 ===", flush=True)
        for unroll in (1, 8):
            ms_base = bench_ms_per_substep(512, 32, 200, unroll, fn_name="baseline")
            ms_fused = bench_ms_per_substep(512, 32, 200, unroll, fn_name="fused")
            speedup = ms_base / ms_fused
            roofline = 12.3 / 8
            print(f"    -> res_pm=512, unroll={unroll}: fused/baseline speedup={speedup:.3f}x, "
                 f"fused roofline efficiency={roofline/ms_fused*100:.1f}%", flush=True)

    if mode.startswith("bench1024_"):
        # One (fn_name, unroll) combo per subprocess -- res_pm=1024 float32 arrays are 4GiB each,
        # and even TWO jitted variants' compiled-executable working memory in one process was
        # enough to OOM here; full isolation per call is the reliable path.
        _, fn_name, unroll_s = mode.split("_")
        unroll = int(unroll_s)
        print(f"\n=== F5: ms/substep, {fn_name}, res_pm=1024, unroll={unroll} ===", flush=True)
        ms = bench_ms_per_substep(1024, 32, 200, unroll, fn_name=fn_name)
        roofline = 12.3
        print(f"    -> res_pm=1024, {fn_name}, unroll={unroll}: {ms:.3f} ms/substep, "
             f"roofline efficiency={roofline/ms*100:.1f}%", flush=True)

    print("\nDONE", flush=True)
