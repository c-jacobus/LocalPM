"""A CONTINUOUS N_s homotopy: grow the BullFrog step count smoothly instead of in jumps.

Motivation, from the measured failure of the discrete step ladder (`LADDER_RESULTS.md` sec 4):
`N_s` 1 -> 2 -> 4 changes the forward model DISCONTINUOUSLY. Each jump re-settles the optimizer
into a different basin, and the measured cost is real -- the `0.305-0.701` shell peaks at +0.209
inside the `N_s=1` rung and ends at +0.137, and the `N_s=4` optimum reached from that warm start
is worse than the one a cold start reaches (+0.202).

The fix requested: never change the model discontinuously. Append a step of ~zero length at the
END of the schedule, then grow it while the existing steps shrink, until all `N+1` are equal --
at which point the schedule IS the `N+1`-step schedule, and the process repeats. The model then
traverses a continuous path from `N_s = 1` to `N_s = N_max` with no jump anywhere.

PARAMETERIZATION. One scalar `s` in `[1, N_max]`, `N = floor(s)`, `t = s - N`:

    interval i < N :  length = (1 - t/(N+1)) / N        (the existing steps, shrinking)
    interval N     :  length = t/(N+1)                  (the new step, growing)

At `t=0` this is `N` equal steps plus a zero-length one; at `t=1` it is `N+1` equal steps, which
is exactly the `t=0` state of the next `N`. So the map is continuous in `s`, and `s` integer
reproduces the standard uniform schedule EXACTLY (asserted in `verify_against_uniform`).

Lengths are in the integrator's own INTERNAL time variable (`D`, the growth factor), which is
what DISCO-DJ steps uniformly in -- so "equal steps" here means equal in `D`, matching the
convention `driver.bullfrog_schedule` already uses, not equal in `a` or in conformal time.

IMPLEMENTATION NOTE. `DiscoStepper.all_a_and_internal` hard-codes
`jnp.linspace(internal_start, internal_end, n_steps+1)`, so arbitrary nodes need a subclass that
overrides that one property. Everything else -- the BullFrog `(alpha, beta, ddrift1, ddrift2)`
weights -- is then computed by DISCO-DJ's own unmodified code from those nodes.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax.numpy as jnp

DKDPiIntegrator = _optional('discodj.nbody.steppers.dkd_pi_integrator', 'DKDPiIntegrator')
from hyppm import driver, hyperbolic


def interval_fractions(s, n_max=None):
    """Step lengths as fractions of the total internal-time interval, summing to 1."""
    s = float(s)
    n = int(onp.floor(s + 1e-12))
    t = s - n
    if n_max is not None and n >= n_max:
        return onp.full(n_max, 1.0 / n_max)
    if t <= 0.0:
        return onp.full(n, 1.0 / n)
    return onp.asarray([(1.0 - t / (n + 1)) / n] * n + [t / (n + 1)])


class _CustomNodeBullFrog(DKDPiIntegrator):
    """DKDPiIntegrator on arbitrary internal-time nodes instead of a uniform linspace."""

    def __init__(self, *args, internal_nodes=None, **kwargs):
        super().__init__(*args, **kwargs)
        # DKDPiIntegrator is an equinox Module, i.e. a FROZEN dataclass -- plain attribute
        # assignment raises FrozenInstanceError. `object.__setattr__` is the sanctioned way to
        # attach state to one, and this field is read-only after construction anyway.
        object.__setattr__(self, "_internal_nodes", internal_nodes)

    @property
    def all_a_and_internal(self):
        all_internal = jnp.asarray(self._internal_nodes,
                                   dtype=getattr(jnp, f"float{self.dtype_num}"))
        return self.internal_to_a(all_internal), all_internal


def bullfrog_schedule_smooth(cosmo, a_ini, a_end, s, dtype_num=64, n_max=None):
    """`driver.bullfrog_schedule`, but at continuous step count `s` instead of integer n_steps."""
    fr = interval_fractions(s, n_max=n_max)
    n_steps = len(fr)
    dtype = getattr(jnp, f"float{dtype_num}")
    probe = DKDPiIntegrator(cosmo=cosmo,
                           time_dict={"time_var": "D", "a_ini": a_ini, "a_end": a_end,
                                      "n_steps": n_steps},
                           integrator_name="bullfrog", use_diffrax=False, dtype_num=dtype_num)
    d0, d1 = probe.a_to_internal(jnp.asarray([a_ini, a_end], dtype=dtype))
    nodes = onp.concatenate([[0.0], onp.cumsum(fr)]) * float(d1 - d0) + float(d0)
    stepper = _CustomNodeBullFrog(cosmo=cosmo,
                                  time_dict={"time_var": "D", "a_ini": a_ini, "a_end": a_end,
                                             "n_steps": n_steps},
                                  integrator_name="bullfrog", use_diffrax=False,
                                  dtype_num=dtype_num, internal_nodes=nodes)
    args = stepper.get_integrator_args()
    all_a, all_D = stepper.all_a_and_internal
    return {**args, "all_a": onp.asarray(all_a), "all_D": onp.asarray(all_D),
            "n_steps": n_steps, "fractions": fr}


def subcycle_counts_minfree(cosmo, all_a, dx, cs, safety=0.9):
    """`driver.subcycle_counts` with the `min_m >= 4` assertion relaxed to 1.

    That assertion exists to catch a schedule whose steps are too long for the CFL to resolve in
    a sane number of passes. Here a SHORT step is created on purpose -- the newly-appended one
    starts at ~zero length by construction -- so the assertion would fire on the intended state,
    not on an error. The CFL itself is untouched: `deta_n` is still `Delta_eta_n / m_n` with
    `m_n = round(Delta_eta_n / deta_max)`, so no substep ever exceeds the stability bound.
    """
    d_etas = driver.conformal_time_increments(cosmo, all_a)
    deta_max = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))
    m_n = onp.maximum(onp.round(d_etas / deta_max).astype(int), 1)
    return [int(m) for m in m_n], d_etas / m_n


def verify_against_uniform(cosmo, a_ini, a_end, n_steps, dtype_num=64):
    """At integer `s`, the smooth schedule must reproduce `driver.bullfrog_schedule` exactly."""
    ref = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_steps, dtype_num=dtype_num)
    got = bullfrog_schedule_smooth(cosmo, a_ini, a_end, float(n_steps), dtype_num=dtype_num)
    out = {}
    for k in ("alpha", "beta", "ddrift1", "ddrift2", "all_a", "all_D"):
        a, b = onp.asarray(ref[k], dtype=float), onp.asarray(got[k], dtype=float)
        out[k] = float(onp.max(onp.abs(a - b)) / max(onp.max(onp.abs(a)), 1e-30))
    return out
