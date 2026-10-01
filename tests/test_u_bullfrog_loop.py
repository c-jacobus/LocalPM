"""Gate U -- `hyppm.bullfrog` removes the three traps that kept recurring in hand-rolled loops.

Each test corresponds to one failure this project actually hit, more than once:

  U1  a resolved schedule reproduces `driver.bullfrog_schedule`/`subcycle_counts` exactly, and
      `uniform_m()` preserves each step's ELAPSED time (it is a discretization change, not a
      schedule change);
  U2  a function taking a schedule is `jax.jit`-traceable -- the thing `hyppm.chunked.run_chunk`
      is not, which is why `pmap` is unavailable for any chunk loop built on it;
  U3  `scan` and `loop` modes agree on the FORWARD and on the GRADIENT;
  U4  the per-step scalars never promote a float32 carry (the weak-vs-strong Python-float trap
      that makes `lax.scan` fail with "carry input and carry output must have equal types");
  U5  scan mode's compiled temp memory grows far more slowly per step than the unrolled loop's --
      the 2 GiB/step leak that made RES=512 impossible.

Run: pytest tests/test_u_bullfrog_loop.py -q
"""
import json
import os
from pathlib import Path

import numpy as onp
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import bullfrog, driver, hyperbolic
from discodj import DiscoDJ

OUT = Path(os.environ.get("HYPPM_OUT", "results"))
# same convention as every other gate here: DISCO-DJ takes Omega_c, not Omega_m
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822,
                    sigma8=0.8105)
A_INI, BOX, RES, N_P, CS = 1.0 / 50.0, 200.0, 16, 8, 1.0
DX = BOX / RES


@pytest.fixture(scope="module")
def cosmo():
    return (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=COSMO_KWARGS,
                    precision="double").with_timetables()).cosmo


@pytest.fixture(scope="module")
def sched(cosmo):
    return bullfrog.resolve(cosmo, A_INI, 1.0, N_P, DX, CS)


def test_u1_schedule_matches_driver_and_uniform_m_preserves_elapsed_time(cosmo, sched):
    ref = driver.bullfrog_schedule(cosmo, A_INI, 1.0, N_P, dtype_num=64)
    m_ref, deta_ref = driver.subcycle_counts(cosmo, ref["all_a"], DX, CS)
    for key, got in (("alpha", sched.alpha), ("beta", sched.beta),
                     ("ddrift1", sched.ddrift1), ("ddrift2", sched.ddrift2)):
        assert onp.allclose(onp.asarray(got), onp.asarray(ref[key]), rtol=0, atol=0), key
    assert list(sched.m_n) == list(m_ref)
    assert onp.allclose(onp.asarray(sched.deta_n), onp.asarray(deta_ref), rtol=0, atol=0)

    u = sched.uniform_m()
    assert u.is_uniform_m()
    elapsed = [m * d for m, d in zip(sched.m_n, sched.deta_n)]
    elapsed_u = [m * d for m, d in zip(u.m_n, u.deta_n)]
    assert onp.allclose(elapsed, elapsed_u, rtol=1e-12), "uniform_m changed the elapsed time"
    assert sched.uniform_m_cost > 1.0


def test_u2_schedule_is_jit_traceable(sched):
    """The whole point: a schedule can cross a `jit` boundary, a `cosmo` cannot."""
    def f(x):
        def body(c, carry):
            return carry * c.alpha + c.beta * x
        return bullfrog.run_steps(sched, jnp.float64(1.0), body, mode="loop")

    val = jax.jit(f)(jnp.float64(0.5))
    assert onp.isfinite(float(val))
    # and the same through scan
    def g(x):
        def body(c, carry):
            return carry * c.alpha + c.beta * x
        return bullfrog.run_steps(sched, jnp.float64(1.0), body, mode="scan")
    assert onp.isfinite(float(jax.jit(g)(jnp.float64(0.5))))


def _toy_dynamics(sched, mode):
    """A stand-in with the same SHAPE as a real BullFrog step: drift, a field subcycle with a
    per-step substep count, a kick. Small enough to run in a gate, structured enough that the
    substitutions being tested (uniform `m`, dtype matching) actually bite."""
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))

    def run(delta):
        phi = jnp.zeros((RES,) * 3, dtype=jnp.float32)
        carry = (jnp.float32(0.0), jnp.float32(1.0), phi, phi)

        def body(c, carry):
            s, v, phi, phi_prev = carry
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta, DX, c.deta, CS, tau, c.m)
            v = c.alpha * v + c.beta * jnp.mean(phi)
            return (s + c.ddrift1 * v + c.ddrift2 * v, v, phi, phi_prev)

        s, v, phi, _ = bullfrog.run_steps(sched, carry, body, mode=mode)
        return jnp.sum(phi ** 2) + s + v

    return run


def test_u3_scan_matches_loop_forward_and_gradient(sched):
    rng = onp.random.default_rng(0)
    delta = jnp.asarray(rng.normal(size=(RES,) * 3).astype(onp.float32) * 1e-3)
    f_loop = jax.jit(_toy_dynamics(sched, "loop"))
    f_scan = jax.jit(_toy_dynamics(sched, "scan"))
    v_loop, v_scan = float(f_loop(delta)), float(f_scan(delta))
    assert abs(v_scan - v_loop) / max(abs(v_loop), 1e-30) < 2e-4, (v_loop, v_scan)

    g_loop = onp.asarray(jax.jit(jax.grad(_toy_dynamics(sched, "loop")))(delta))
    g_scan = onp.asarray(jax.jit(jax.grad(_toy_dynamics(sched, "scan")))(delta))
    n_l, n_s = onp.linalg.norm(g_loop), onp.linalg.norm(g_scan)
    a, b = g_loop.ravel(), g_scan.ravel()
    corr = float(a @ b / onp.sqrt((a @ a) * (b @ b)))
    assert corr > 0.999, corr
    assert abs(n_s - n_l) / max(n_l, 1e-30) < 2e-3, (n_l, n_s)
    with open(OUT / "gate_u_bullfrog.json", "w") as fh:
        json.dump(dict(v_loop=v_loop, v_scan=v_scan, grad_corr=corr,
                       grad_norm_loop=float(n_l), grad_norm_scan=float(n_s),
                       uniform_m_cost=sched.uniform_m_cost), fh, indent=1)


def test_u4_step_scalars_do_not_promote_a_float32_carry(sched):
    """The trap: a Python float is weakly typed and never promotes; a float64 array does, and
    `lax.scan` then rejects the carry. `run_steps` must match the carry's own dtype."""
    carry0 = (jnp.zeros(3, dtype=jnp.float32), jnp.zeros((2, 2), dtype=jnp.float32))
    seen = {}

    def body(c, carry):
        seen["dtype"] = c.alpha.dtype
        a, b = carry
        return (a + c.alpha, b * c.beta)

    for mode in ("loop", "scan"):
        out = bullfrog.run_steps(sched, carry0, body, mode=mode)
        assert seen["dtype"] == jnp.float32, (mode, seen["dtype"])
        assert all(leaf.dtype == jnp.float32 for leaf in jax.tree_util.tree_leaves(out)), mode


def test_u5_scan_bounds_the_per_step_memory_growth(sched, cosmo):
    """The 2 GiB/step leak, at a size a gate can afford. Only the SLOPE is asserted."""
    def temp_gib(mode, n_p):
        s = bullfrog.resolve(cosmo, A_INI, 1.0, n_p, DX, CS)
        f = jax.jit(jax.grad(_toy_dynamics(s, mode)))
        delta = jnp.zeros((RES,) * 3, dtype=jnp.float32)
        m = f.lower(delta).compile().memory_analysis()
        return getattr(m, "temp_size_in_bytes", 0) / 1024 ** 3

    slope = {}
    for mode in ("loop", "scan"):
        lo, hi = temp_gib(mode, 2), temp_gib(mode, 8)
        slope[mode] = (hi - lo) / 6.0
    assert slope["scan"] <= slope["loop"] + 1e-12, slope
    # the loop's growth is the defect; scan's must be a small fraction of it (or both ~0 at this
    # toy size, which the equality above already covers)
    if slope["loop"] > 1e-4:
        assert slope["scan"] < 0.5 * slope["loop"], slope
