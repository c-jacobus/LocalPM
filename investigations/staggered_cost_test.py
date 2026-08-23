"""Step 6 of the staggered vector-field task: the cost question, tested honestly rather than
assumed. A staggered vector-field solver needs to relax 3 face-registered fields (g_x, g_y, g_z)
per BullFrog step instead of `run_no_split`'s single phi -- naively 3x the field-substep loop's own
cost share (~32% of a 4.81s warm RES_PM=192 total per CLAUDE.md's "efficiency gap" numbers).
Does `jax.vmap`-batching the 3 components' own substep loops together reduce this multiplier
meaningfully, given the prior finding that a SINGLE field's substep loop already only reaches
~36% of A100 peak bandwidth (`profile_substep_memory.py`) -- i.e. is there real headroom for
concurrent work to not cost the full 3x?

Uses the SAME `hyperbolic.step` recursion (matching `field_subcycle`'s own scan pattern, per
`bench_vmap_vs_serial.py`'s established benchmarking style in this project) at the fiducial
RES_PM=192 mesh and a representative substep count (m=509, CLAUDE.md's own quoted N_p=6 relaxed-
regime number). This is a PURE TIMING test -- no accuracy claim, independent of whether the
staggered force's own momentum-conservation defect (staggered_momentum_check.py) is ever resolved;
reported regardless, since it answers a generically useful question for this project (does a
3x-more-fields workload actually cost 3x) even though this specific application does not (yet)
clear the momentum gate.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic

RES_PM = 192
BOXSIZE = 1000.0
DX = BOXSIZE / RES_PM
CS = 1.0
TAU = 0.6
M = 509  # CLAUDE.md's own quoted N_p=6 relaxed-regime substep count
DETA = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))


def make_field(key):
    return jax.random.normal(key, (RES_PM, RES_PM, RES_PM), dtype=jnp.float64) * 0.01


def serial_3x(g0_list, gprev0_list, source_list):
    outs = []
    for g0, gprev0, source in zip(g0_list, gprev0_list, source_list):
        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, source, DX, DETA, CS, TAU), None
        (g, gprev), _ = jax.lax.scan(body, (g0, gprev0), None, length=M)
        outs.append(g)
    return outs


def batched_3x(g0_stack, gprev0_stack, source_stack):
    def single(g0, gprev0, source):
        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, source, DX, DETA, CS, TAU), None
        (g, gprev), _ = jax.lax.scan(body, (g0, gprev0), None, length=M)
        return g
    return jax.vmap(single)(g0_stack, gprev0_stack, source_stack)


def time_call(fn, *args, n_repeat=2):
    # first call: includes compile
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    t_cold = time.time() - t0
    # subsequent calls: warm (compiled) cost
    ts = []
    for _ in range(n_repeat):
        t0 = time.time()
        out = fn(*args)
        jax.block_until_ready(out)
        ts.append(time.time() - t0)
    return t_cold, min(ts)


def main():
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, 6)
    g0_list = [make_field(keys[i]) for i in range(3)]
    gprev0_list = [make_field(keys[i]) for i in range(3)]
    source_list = [make_field(keys[i]) for i in range(3)]

    single_g0, single_gprev0, single_source = g0_list[0], gprev0_list[0], source_list[0]

    def single_field_relax(g0, gprev0, source):
        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, source, DX, DETA, CS, TAU), None
        (g, gprev), _ = jax.lax.scan(body, (g0, gprev0), None, length=M)
        return g

    jitted_single = jax.jit(single_field_relax)
    jitted_serial3 = jax.jit(serial_3x)
    jitted_batched3 = jax.jit(batched_3x)

    print(f"RES_PM={RES_PM}, M={M} substeps\n")

    t_cold, t_warm = time_call(jitted_single, single_g0, single_gprev0, single_source)
    print(f"1x SINGLE field relax:  cold={t_cold:.3f}s  warm={t_warm:.3f}s")

    t_cold, t_warm = time_call(jitted_serial3, g0_list, gprev0_list, source_list)
    print(f"3x SERIAL (python loop over 3 jit-scan calls):  cold={t_cold:.3f}s  warm={t_warm:.3f}s"
         f"  (warm multiplier vs 1x: {t_warm / max(t_warm, 1e-9):.2f}x placeholder)")
    t_warm_serial3 = t_warm

    g0_stack = jnp.stack(g0_list)
    gprev0_stack = jnp.stack(gprev0_list)
    source_stack = jnp.stack(source_list)
    t_cold, t_warm = time_call(jitted_batched3, g0_stack, gprev0_stack, source_stack)
    print(f"3x VMAP-BATCHED (single jit-vmap-scan call): cold={t_cold:.3f}s  warm={t_warm:.3f}s")
    t_warm_batched3 = t_warm

    # reference: warm single-field time, for the "ideal" multiplier comparison
    t_cold_1x, t_warm_1x = time_call(jitted_single, single_g0, single_gprev0, single_source)
    print(f"\n1x reference (repeat): warm={t_warm_1x:.3f}s")
    print(f"\nActual measured multiplier, serial 3x vs 1x:  {t_warm_serial3 / t_warm_1x:.2f}x  (naive expectation: 3.00x)")
    print(f"Actual measured multiplier, vmap-batched 3x vs 1x: {t_warm_batched3 / t_warm_1x:.2f}x")
    print(f"vmap speedup over serial (3x workload): {t_warm_serial3 / t_warm_batched3:.2f}x")


if __name__ == "__main__":
    main()
