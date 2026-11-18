"""Task B (NEXT_STEPS_2LPT_AND_SAMPLER.md sec 2): a fast, JIT+grad-able forward model
`delta_ini -> final_density`, for the sampler-premise experiment.

Building this required bypassing DiscoDJ's own object machinery for the IC/2LPT step: calling
`DiscoDJ(...).with_external_ics(delta=delta_ini).with_lpt(...)` INSIDE a `jax.jit`/`jax.grad` trace
fails (`bullfrog_schedule`'s own `onp.asarray()` chokes on a tracer that leaks in through DiscoDJ's
own pytree-reconstruction path when a NEW DiscoDJ instance is built mid-trace, even though `cosmo`
itself is untouched) -- confirmed directly, not assumed. Plain `jax.grad` (no enclosing `jax.jit`)
DOES work but costs ~16s/call at RES=32 (unusable for an HMC chain needing thousands of gradient
evaluations).

Fix: `local_2lpt.fft_2lpt` (a pure, DiscoDJ-object-free JAX reimplementation of DISCO-DJ's own
exact-growth 2LPT, verified to match `dj._lpt.psi["psi_1"]`/`["psi_2_ex"]` to 3.8e-16/4.7e-16
relative) replaces the DiscoDJ-object 2LPT step entirely, and the per-BullFrog-step dynamics reuse
`run_no_split_jitted.py`'s own already-validated jit pattern (schedule extracted to hashable Python
scalars OUTSIDE the trace, `functools.lru_cache`-keyed `jax.jit`). Composing these gives one fully
jittable, grad-able `delta_ini -> final_density` function.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

DiscoDJ = _optional('discodj', 'DiscoDJ')
scatter = _optional('discodj.core.scatter_and_gather', 'scatter')
from hyppm import driver, forcesplit, hyperbolic

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.run_no_split_jitted import _build_jitted_loop

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
CS = 1.0


@functools.lru_cache(maxsize=8)
def _build_forward(res, boxsize, n_bullfrog_steps):
    """One-time (cached) setup: concrete cosmo/schedule/Lagrangian-grid, then a single jitted
    `delta_ini -> final_density` closure. Everything cosmo-dependent is resolved to plain Python
    floats/ints or concrete arrays BEFORE the jit boundary, per the standing pattern in
    `run_no_split_jitted.py`."""
    dx = boxsize / res
    k_f = 2 * onp.pi / boxsize
    tau = float(hyperbolic.critical_damping(CS, k_f))

    dj_base = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=COSMO_KWARGS, precision="double")
              .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
    cosmo = dj_base.cosmo
    q = jnp.asarray(onp.asarray(dj_base.q)).reshape(-1, 3)
    n_part_tot = int(q.shape[0])

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    E_i = float(forcesplit.growth_E(cosmo, A_INI))
    dEdD_i = float(cosmo.get_interpolated_property(A_INI, "a", "D2plusda") / cosmo.Dplusda(A_INI))

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_bullfrog_steps, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = tuple(float(d) for d in deta_n)
    m_n = tuple(int(m) for m in m_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])

    jitted_loop = _build_jitted_loop(res, boxsize, n_part_tot, n_bullfrog_steps, dx, CS, tau, 64,
                                     2, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s)

    def forward(delta_ini):
        psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
        gp, gm = psi_1.reshape(-1, 3), psi_2_ex.reshape(-1, 3)
        x0 = q + forcesplit.psi_2lpt(D_i, E_i, gp, gm)
        pi0 = gp + dEdD_i * gm
        x, pi, _ = jitted_loop(x0, pi0)
        mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)
        return scatter(mesh0, x, n_part_tot, res, boxsize, dtype_num=64, worder=2)

    return jax.jit(forward), {"cosmo": cosmo, "q": q, "D_i": D_i, "E_i": E_i, "dEdD_i": dEdD_i,
                              "tau": tau, "dx": dx}


def get_forward(res, boxsize, n_bullfrog_steps=6):
    """Public entry point: jit+grad-able `forward(delta_ini) -> final_density`, cached by
    (res, boxsize, n_bullfrog_steps)."""
    fwd, _ = _build_forward(res, boxsize, n_bullfrog_steps)
    return fwd


if __name__ == "__main__":
    import time
    from discodj.core.grids import get_fourier_grid

    RES, BOXSIZE = 32, 150.0
    forward = get_forward(RES, BOXSIZE)

    def loss(d):
        fd = forward(d)
        return 0.5 * jnp.sum(fd ** 2)

    grad_fn = jax.jit(jax.grad(loss))
    key = jax.random.PRNGKey(0)
    d0 = jax.random.normal(key, (RES, RES, RES), dtype=jnp.float64) * 0.02

    t0 = time.time()
    g = grad_fn(d0)
    g.block_until_ready()
    print(f"compile+run: {time.time() - t0:.2f}s")

    t0 = time.time()
    for i in range(5):
        g = grad_fn(d0 + 0.001 * i)
        g.block_until_ready()
    print(f"warm per-call: {(time.time() - t0) / 5:.4f}s  norm={float(jnp.linalg.norm(g)):.4f}")
