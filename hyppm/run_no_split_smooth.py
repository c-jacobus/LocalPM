"""`run_no_split_jitted` at a CONTINUOUS step count `s`, for the smooth N_s homotopy.

Reuses `run_no_split_jitted._build_jitted_loop` UNMODIFIED -- the only thing that changes is
which frozen schedule is handed to it, so the dynamics are the same validated code path.

COST OF A SCHEDULE CHANGE. `_build_jitted_loop` is `lru_cache`d on the schedule scalars, and
`m_n` (the per-step substep counts) are baked into the trace, so every distinct `s` forces one
XLA compile. The homotopy is therefore run on a QUANTIZED `s` grid -- `n_stops` values between 1
and `N_max` -- rather than a genuinely continuous one: `n_stops` compiles, not one per iteration.
That is the real constraint on "smooth", and it is a compile-time constraint, not a physics one.
"""
import numpy as onp
import jax.numpy as jnp

from hyppm import driver, hyperbolic, kernelsplit
from hyppm.run_no_split_jitted import _build_jitted_loop
from hyppm.inference.smooth_step_schedule import bullfrog_schedule_smooth, subcycle_counts_minfree

_CACHE = {}


def frozen_schedule_at_s(cosmo, boxsize, res_pm, a_ini, a_end, s, cs=1.0, safety=0.9,
                         dtype_num=64, n_max=None):
    dx = boxsize / res_pm
    key = (id(cosmo), float(a_ini), float(a_end), round(float(s), 9), float(dx), float(cs),
           float(safety), int(dtype_num), n_max)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit[1]
    sch = bullfrog_schedule_smooth(cosmo, a_ini, a_end, s, dtype_num=dtype_num, n_max=n_max)
    m_n, deta_n = subcycle_counts_minfree(cosmo, sch["all_a"], dx, float(cs), safety=safety)
    frozen = {
        "m_n": tuple(int(m) for m in m_n),
        "deta_n": tuple(float(d) for d in deta_n),
        "alphas": tuple(float(a) for a in sch["alpha"]),
        "betas": tuple(float(b) for b in sch["beta"]),
        "ddrift1s": tuple(float(d) for d in sch["ddrift1"]),
        "ddrift2s": tuple(float(d) for d in sch["ddrift2"]),
        "a_final": float(sch["all_a"][-1]),
        "n_steps": int(sch["n_steps"]),
        "fractions": sch["fractions"],
    }
    _CACHE[key] = (cosmo, frozen)
    return frozen


def run_no_split_at_s(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end, s,
                      cs=1.0, tau=None, safety=0.9, dtype_num=64, worder=2, n_max=None):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = int(q.shape[0])
    tau, cs = float(tau), float(cs)
    sched = frozen_schedule_at_s(cosmo, boxsize, res_pm, a_ini, a_end, s, cs=cs, safety=safety,
                                 dtype_num=dtype_num, n_max=n_max)
    loop = _build_jitted_loop(res_pm, boxsize, n_part_tot, sched["n_steps"], dx, cs, tau,
                              dtype_num, worder, sched["m_n"], sched["deta_n"], sched["alphas"],
                              sched["betas"], sched["ddrift1s"], sched["ddrift2s"])
    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi, _A = loop(x0.astype(dtype), pi0.astype(dtype))
    return {"pos": x, "pi": pi, "a": sched["a_final"]}
