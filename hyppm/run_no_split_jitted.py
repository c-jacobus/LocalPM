"""The single biggest efficiency finding of this investigation: `driver.run_no_split` is a plain
Python `for` loop over BullFrog steps, dispatching `scatter`/`gather` (custom_vjp/custom_jvp-
decorated, NOT auto-jitted) and `field_subcycle` (internally `jax.lax.scan`-based, but called
separately per step) EAGERLY -- no enclosing `jax.jit` wraps the outer loop at all. Wrapping the
SAME, UNMODIFIED computation in one `jax.jit` gives a real, measured 3.8x speedup (4.79s->1.27s at
the fiducial RES_PM=192 config) with the output UNCHANGED (2e-16 relative, pure dispatch-overhead
removal, not a numerics or fusion change) -- dwarfing idea #4's own "1.3-2.5x from kernel fusion"
estimate, and requiring NONE of that work.

Why `driver.run_no_split` itself can't just be wrapped in `jax.jit` directly: it takes `cosmo` (a
DISCO-DJ `Cosmology` object) as an argument, which is not registered as a JAX pytree -- jitting a
function that closes over/receives a non-pytree object needs that object's own attributes
extracted into plain Python/numpy BEFORE entering the jitted region (exactly what `run_no_split`
already does for its OWN per-step schedule values -- `alpha_n`/`beta_n`/etc. are already plain
Python floats via `float(schedule[...][n])` -- this duplicate just moves that extraction in front
of a `jax.jit`-wrapped loop instead of leaving the loop itself eager).
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

scatter = _optional('discodj.core.scatter_and_gather', 'scatter')
from hyppm import driver, kernelsplit, hyperbolic

# CAUTION, a real bug caught in this session's own first attempt: `jax.jit` wrapping a freshly
# defined closure INSIDE a function that gets called repeatedly does NOT hit JAX's compilation
# cache on subsequent calls (a new closure object each time looks like a different function to
# jit's own cache) -- silently paying full recompilation cost every single call, which is exactly
# what happened first here (measured speedup dropped from a real 3.8x to a fake, compile-time-
# dominated 1.21x). Fixed via `functools.lru_cache` keyed on the STATIC schedule values (as
# hashable tuples), so the SAME jitted function object is reused across calls with the same
# config -- exactly the pattern real repeated use (e.g. an inference loop re-evaluating the same
# configuration with different ICs) needs to see the full benefit.


@functools.lru_cache(maxsize=32)
def _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                       worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s):
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
        phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi
        A_mid_first = None
        for n in range(n_bullfrog_steps):
            x_mid = x + ddrift1s[n] * pi
            mesh0 = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])
            A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, boxsize, res_pm,
                                                         dtype_num=dtype_num, worder=worder)
            if n == 0:
                A_mid_first = A_mid
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi, A_mid_first

    return jax.jit(full_loop)


_SCHEDULE_CACHE = {}


def freeze_schedule(cosmo, boxsize, res_pm, a_ini, a_end, n_bullfrog_steps, cs=1.0, safety=0.9,
                    dtype_num=64, budget_frac=1.0):
    """Compute the (non-differentiable, purely-static) BullFrog schedule ONCE and memoize it as
    plain Python scalars.

    Why this exists: `driver.bullfrog_schedule` ends with `onp.asarray(all_a)`. That is fine at
    top level, but ANY jnp operation performed while some other trace is active (a `jax.lax.cond`
    or `lax.while_loop` body -- e.g. the line search inside `optax.lbfgs`, or any external
    optimizer that wraps the objective) yields a TRACER, and `onp.asarray()` on a tracer raises
    `TracerArrayConversionError`. This is this program's own "Obstacle 1" generalized: the fix of
    "drop the outer jax.jit" only removes traces WE construct, not ones a library constructs
    around our objective.

    The schedule depends on nothing traced -- only `(cosmo, a_ini, a_end, n_steps, dx, safety,
    dtype)` -- so computing it once outside any trace and reusing the frozen scalars removes the
    trace-dependence entirely. Call `freeze_schedule(...)` once at setup (or just call
    `run_no_split_jitted` once at top level) and every later call, from inside any trace, hits the
    cache and never touches `jnp`/`onp.asarray` again.

    Keyed on `id(cosmo)` plus the scalars; the cosmo object is kept alive in the cache entry so the
    id cannot be recycled onto a different object."""
    dx = boxsize / res_pm
    key = (id(cosmo), float(a_ini), float(a_end), int(n_bullfrog_steps), float(dx), float(cs),
           float(safety), int(dtype_num), float(budget_frac))
    hit = _SCHEDULE_CACHE.get(key)
    if hit is not None:
        return hit[1]
    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, float(cs), safety=safety)
    frozen = {
        # TRUNCATED-PASS budget (B.3). `m_n` is the substep COUNT and `deta_n` the per-substep
        # time increment, passed separately to `driver.field_subcycle` -- so scaling `m_n` alone
        # UNDER-RELAXES the field solve while leaving `deta_n` at its CFL-safe value. That is
        # stable. It is NOT the same knob as the earlier `m_substep_multiplier` scan, which scaled
        # `deta` to cover the same elapsed time in fewer passes and therefore crossed
        # `hyperbolic.max_stable_deta` -- that one has a hard cliff at `mult ~ 0.89` and is NaN
        # below `0.88`. Truncating passes trades ACCURACY for cost; inflating `deta` trades
        # STABILITY, and only the first is a usable lever.
        "m_n": tuple(max(1, int(round(budget_frac * int(m)))) for m in m_n),
        "deta_n": tuple(float(d) for d in deta_n),
        "budget_frac": float(budget_frac),
        "m_n_full": tuple(int(m) for m in m_n),
        "alphas": tuple(float(a) for a in schedule["alpha"]),
        "betas": tuple(float(b) for b in schedule["beta"]),
        "ddrift1s": tuple(float(d) for d in schedule["ddrift1"]),
        "ddrift2s": tuple(float(d) for d in schedule["ddrift2"]),
        "a_final": float(schedule["all_a"][-1]),
    }
    _SCHEDULE_CACHE[key] = (cosmo, frozen)   # hold cosmo so id() stays valid
    return frozen


def run_no_split_jitted(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                        n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                        dtype_num=64, worder=2, check_momentum=True, budget_frac=1.0):
    """Exact duplicate of `driver.run_no_split`'s own loop and math, with ONE change: the
    per-BullFrog-step array computation (scatter/field_subcycle/gather/kick) is wrapped in a
    single `jax.jit`, cached across calls (see module docstring) via `_build_jitted_loop`, with
    all schedule-derived per-step scalars (`m_n`, `deta_n`, `alpha_n`, etc.) extracted to plain
    Python floats/ints as HASHABLE tuples (the cache key) BEFORE entering the jitted region."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = int(q.shape[0])

    if tau is None:
        if k_split_hint is None:
            raise ValueError("Must supply either tau or k_split_hint (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))
    tau = float(tau)
    cs = float(cs)

    # Frozen/memoized (see `freeze_schedule`): after the first top-level call, this touches no
    # `jnp` op and no `onp.asarray`, so the whole function is safe to call from INSIDE an external
    # trace (a `lax.cond` line search, etc.), not just at top level.
    sched = freeze_schedule(cosmo, boxsize, res_pm, a_ini, a_end, n_bullfrog_steps, cs=cs,
                            safety=safety, dtype_num=dtype_num, budget_frac=budget_frac)
    m_n, deta_n = sched["m_n"], sched["deta_n"]
    alphas, betas = sched["alphas"], sched["betas"]
    ddrift1s, ddrift2s = sched["ddrift1s"], sched["ddrift2s"]

    jitted_loop = _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                     dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi, A_mid_first = jitted_loop(x0, pi0)

    if check_momentum:
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_jitted, step 0")

    return {"pos": x, "pi": pi, "a": sched["a_final"]}


if __name__ == "__main__":
    import time
    from discodj import DiscoDJ
    from hyppm import forcesplit

    print("=== Regression check + speedup, fiducial RES_PM=192 config ===")
    RES, RES_PM, BOXSIZE = 256, 192, 1000.0
    Z_INIT, N_P, SEED = 49.0, 6, 0
    A_INI, A_END = 1.0 / (1.0 + Z_INIT), 1.0
    COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
    CS = 1.0
    K_F = 2 * onp.pi / BOXSIZE
    TAU = float(hyperbolic.critical_damping(CS, K_F))

    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini, grad_inv_mu2 = jnp.asarray(grad_phi_ini).reshape(-1, 3), jnp.asarray(grad_inv_mu2).reshape(-1, 3)

    print("--- Scenario A: SINGLE call, cold (no prior warm-up) -- the realistic cost of ONE "
         "simulation run, compile+execute both counted, since a real run only calls this once ---")
    t0 = time.time()
    out_ref_cold = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                       N_P, cs=CS, tau=TAU, check_momentum=False)
    jax.block_until_ready(out_ref_cold["pos"])
    t_ref_cold = time.time() - t0

    t0 = time.time()
    out_jit_cold = run_no_split_jitted(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                       N_P, cs=CS, tau=TAU, check_momentum=True)
    jax.block_until_ready(out_jit_cold["pos"])
    t_jit_cold = time.time() - t0
    print(f"  driver.run_no_split (unmodified), single cold call: {t_ref_cold:.3f}s")
    print(f"  run_no_split_jitted, single cold call:               {t_jit_cold:.3f}s  "
         f"(speedup {t_ref_cold/t_jit_cold:.2f}x)")

    print("\n--- Scenario B: REPEATED call, same config, warm cache -- the realistic cost per "
         "call in an inference/scan loop re-evaluating the same setup with different ICs ---")
    t0 = time.time()
    out_ref = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                  N_P, cs=CS, tau=TAU, check_momentum=False)
    jax.block_until_ready(out_ref["pos"])
    t_ref = time.time() - t0

    t0 = time.time()
    out_jit = run_no_split_jitted(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                  N_P, cs=CS, tau=TAU, check_momentum=False)
    jax.block_until_ready(out_jit["pos"])
    t_jit = time.time() - t0

    rel = float(jnp.linalg.norm(out_jit["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  driver.run_no_split (unmodified), warm repeat: {t_ref:.3f}s")
    print(f"  run_no_split_jitted, warm repeat (cache hit):  {t_jit:.3f}s  (speedup {t_ref/t_jit:.2f}x)")
    print(f"  rel diff (should be ~0):           {rel:.3e}")
    assert rel < 1e-13, "run_no_split_jitted does NOT match driver.run_no_split!"
    print("  PASS: exact regression match, momentum conserved.")
