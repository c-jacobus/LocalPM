"""Task step 4: what does `jax.grad` actually cost, in memory, backpropagating through
`field_subcycle`'s own `jax.lax.scan` AS IT EXISTS TODAY (`driver.field_subcycle`, m in the
thousands at production resolution) -- with and without an explicit `jax.checkpoint` wrapper?
Tested directly (`jax.jit(f).lower(...).compile().memory_analysis()`, this project's own
established technique) rather than reasoned about only in the abstract, per the task's explicit
instruction. Also tests whether the hoisted-projection fix (step 1) changes this picture at all.

A DIFFERENT prediction than the task's own framing is worth checking honestly: `hyperbolic.step`
(hence `field_subcycle`) is an entirely LINEAR/AFFINE recursion in (phi, phi_prev) -- every term is
either a constant-coefficient multiply or a fixed-offset stencil sum, with `delta_res` a FROZEN
(scan-invariant) source, not a nonlinear function of the carry anywhere. A linear map's VJP does
not need the forward trajectory's primal VALUES at all (only the constant coefficients, already
known at trace time) -- so `jax.lax.scan`'s own partial-evaluation-based AD transpose rule may
already produce a near-EMPTY residual stack for this specific scan, in which case memory should
stay flat as m grows, NOT scale with m the way a generic (nonlinear) chained recursion would. This
is different from -- and does not contradict -- this project's own earlier, separate finding that
the OUTER 6-BullFrog-step loop (which DOES include genuinely nonlinear scatter/gather through
particle positions) needs `jax.checkpoint`: this script isolates the INNER field_subcycle scan
ALONE, exactly the scope the task's step 4 asks about.
"""
import subprocess
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import driver, hyperbolic
from run_no_split_field_subcycle_fast import field_subcycle_hoisted, step_no_projection


def field_subcycle_checkpointed(phi, phi_prev, delta_res, dx, deta, cs, tau, m):
    """`driver.field_subcycle`, unmodified math, with the ENTIRE scan call wrapped in
    `jax.checkpoint` (forces the backward pass to recompute the whole m-substep forward chain from
    scratch instead of relying on whatever residuals JAX's default scan-VJP rule would otherwise
    keep)."""
    @jax.checkpoint
    def run(phi, phi_prev):
        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta_res, dx, deta, cs, tau), None
        (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
        return phi, phi_prev
    return run(phi, phi_prev)


def field_subcycle_hoisted_checkpointed(phi, phi_prev, delta_res, dx, deta, cs, tau, m):
    """Same as `field_subcycle_hoisted` (step 1's fix) but with the scan ALSO wrapped in
    `jax.checkpoint`, to test whether the hoisted-projection fix changes the backward-memory
    picture at all."""
    delta_res_projected = delta_res - jnp.mean(delta_res)

    @jax.checkpoint
    def run(phi, phi_prev):
        def body(carry, _):
            a, b = carry
            return step_no_projection(a, b, delta_res_projected, dx, deta, cs, tau), None
        (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
        return phi, phi_prev
    return run(phi, phi_prev)


VARIANTS = {
    "plain (driver.field_subcycle, no checkpoint)": driver.field_subcycle,
    "checkpointed (whole scan, no hoist)": field_subcycle_checkpointed,
    "hoisted (step 1 fix, no checkpoint)": field_subcycle_hoisted,
    "hoisted + checkpointed": field_subcycle_hoisted_checkpointed,
}


def make_loss(variant_fn, delta_res, dx, deta, cs, tau, m):
    def loss(phi0, phi_prev0):
        phi_f, phi_prev_f = variant_fn(phi0, phi_prev0, delta_res, dx, deta, cs, tau, m)
        return 0.5 * jnp.sum(phi_f ** 2) + 0.5 * jnp.sum(phi_prev_f ** 2)
    return loss


def part1_memory_analysis():
    print("=== Part 1: temp_size_in_bytes vs m, at RES_PM=192 and RES_PM=512 ===")
    dx_by_res = {192: 1000.0 / 192, 512: 1000.0 / 512}
    cs, tau = 1.0, 2 * onp.pi / 1000.0 * 2  # deta value below doesn't need to be CFL-exact for this test

    for res_pm, m_list in ((192, (100, 1000, 3055)), (512, (100, 1358, 8148))):
        dx = dx_by_res[res_pm]
        deta = 0.9 * 2.0 / (1.0 * onp.sqrt(12.0 / dx ** 2))
        onp.random.seed(0)
        shape = (res_pm,) * 3
        phi0 = jnp.asarray(onp.random.randn(*shape) * 1e-3)
        phi_prev0 = jnp.asarray(onp.random.randn(*shape) * 1e-3)
        delta_res = jnp.asarray(onp.random.randn(*shape) * 1e-3)

        print(f"\n--- RES_PM={res_pm}, dx={dx:.4f}, deta={deta:.4f} ---")
        for m in m_list:
            print(f"  m={m}:")
            for name, fn in VARIANTS.items():
                loss = make_loss(fn, delta_res, dx, deta, cs, tau, m)
                try:
                    ma = jax.jit(jax.grad(loss, argnums=(0, 1))).lower(phi0, phi_prev0).compile().memory_analysis()
                    temp_gib = ma.temp_size_in_bytes / 2 ** 30
                    print(f"    {name:42s}: temp_size = {temp_gib:8.4f} GiB")
                except Exception as e:
                    print(f"    {name:42s}: COMPILE FAILED ({type(e).__name__}: {e})")


def part2_speed_check(res_pm=512, m=1358):
    print(f"\n=== Part 2: actual jax.grad wall time (executed, not just compiled), RES_PM={res_pm}, m={m} ===")
    dx = 1000.0 / res_pm
    cs, tau = 1.0, 2 * onp.pi / 1000.0 * 2
    deta = 0.9 * 2.0 / (1.0 * onp.sqrt(12.0 / dx ** 2))
    onp.random.seed(0)
    shape = (res_pm,) * 3
    phi0 = jnp.asarray(onp.random.randn(*shape) * 1e-3)
    phi_prev0 = jnp.asarray(onp.random.randn(*shape) * 1e-3)
    delta_res = jnp.asarray(onp.random.randn(*shape) * 1e-3)

    grads = {}
    for name, fn in VARIANTS.items():
        loss = make_loss(fn, delta_res, dx, deta, cs, tau, m)
        grad_fn = jax.jit(jax.grad(loss, argnums=(0, 1)))
        g = grad_fn(phi0, phi_prev0)
        jax.block_until_ready(g)
        times = []
        for _ in range(3):
            t0 = time.time()
            g = grad_fn(phi0, phi_prev0)
            jax.block_until_ready(g)
            times.append(time.time() - t0)
        grads[name] = g
        print(f"  {name:42s}: warm(min of 3) = {min(times):.4f}s")

    ref = grads["plain (driver.field_subcycle, no checkpoint)"]
    for name, g in grads.items():
        if name == "plain (driver.field_subcycle, no checkpoint)":
            continue
        rel0 = float(jnp.linalg.norm(g[0] - ref[0]) / jnp.linalg.norm(ref[0]))
        rel1 = float(jnp.linalg.norm(g[1] - ref[1]) / jnp.linalg.norm(ref[1]))
        print(f"  {name:42s}: rel_diff_grad_phi0={rel0:.3e}  rel_diff_grad_phi_prev0={rel1:.3e}")


def _single_test(variant_key, res_pm, m):
    dx = 1000.0 / res_pm
    cs, tau = 1.0, 2 * onp.pi / 1000.0 * 2
    deta = 0.9 * 2.0 / (1.0 * onp.sqrt(12.0 / dx ** 2))
    onp.random.seed(0)
    shape = (res_pm,) * 3
    phi0 = jnp.asarray(onp.random.randn(*shape) * 1e-3)
    phi_prev0 = jnp.asarray(onp.random.randn(*shape) * 1e-3)
    delta_res = jnp.asarray(onp.random.randn(*shape) * 1e-3)
    fn = VARIANTS[variant_key]
    loss = make_loss(fn, delta_res, dx, deta, cs, tau, m)
    g = jax.jit(jax.grad(loss, argnums=(0, 1)))(phi0, phi_prev0)
    jax.block_until_ready(g)
    print("RESULT: OK")


def part3_oom_boundary(res_pm_list=(512, 768, 1024, 1280, 1536, 2048), timeout_s=900):
    print(f"\n=== Part 3: executed OOM boundary, mesh-only scaling, fixed m=8148 "
         f"(each config a FRESH subprocess, timeout={timeout_s}s) ===")
    print("    NOTE: m=8148 in ONE field_subcycle call at a large mesh is a genuinely large amount "
         "of actual FLOPs (more than production's per-BullFrog-step share) -- a slow but ACTIVELY "
         "COMPUTING run and a true OOM/hang are different outcomes; TIMEOUT is reported as its own "
         "outcome, not silently folded into OOM.")
    for variant_key in ("plain (driver.field_subcycle, no checkpoint)", "checkpointed (whole scan, no hoist)"):
        print(f"\n  variant: {variant_key}")
        for res_pm in res_pm_list:
            time.sleep(3)
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, "--single-test", variant_key, str(res_pm), "8148"],
                    capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                print(f"    RES_PM={res_pm}: TIMEOUT (>{timeout_s}s, not necessarily OOM -- see note above)")
                break
            ok = proc.returncode == 0 and "RESULT: OK" in proc.stdout
            print(f"    RES_PM={res_pm}: {'OK' if ok else 'OOM/FAILED'}")
            if not ok:
                tail = "\n".join(proc.stderr.splitlines()[-6:])
                print(f"      --- stderr tail ---\n{tail}")
                break


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--single-test":
        _single_test(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--part1":
        part1_memory_analysis()
    elif len(sys.argv) > 1 and sys.argv[1] == "--part2":
        part2_speed_check()
    elif len(sys.argv) > 1 and sys.argv[1] == "--part3":
        part3_oom_boundary()
    elif len(sys.argv) > 1 and sys.argv[1] == "--part3-quick":
        part3_oom_boundary(res_pm_list=(768,), timeout_s=900)
    else:
        for part in ("--part1", "--part2", "--part3"):
            print(f"\n########## running {part} as a fresh subprocess ##########")
            sys.stdout.flush()
            proc = subprocess.run([sys.executable, __file__, part])
            if proc.returncode != 0:
                print(f"  ({part} exited with code {proc.returncode})")
