"""One trace-safe, memory-correct way to run a BullFrog step loop.

THREE PROBLEMS THIS EXISTS TO END, each of which has now bitten independently more than once:

**1. The unrolled Python step loop leaks memory through `jax.checkpoint`.** Every hand-rolled
BullFrog loop in this project is `ck = jax.checkpoint(step); for i in range(n_p): ...`, which
LOOKS like it bounds the backward pass and does not: XLA holds all `n_p` steps' residuals live at
once. Measured at `RES=512` / `304^3` patches (`investigations/chunk_grad_memory_probe.py`), the
per-chunk gradient's temp memory is `11.62 / 13.61 / 18.84 / 26.90 GiB` for `N_P = 1/2/4/8` --
about `2 GiB` per step, on a 40 GB device. `SUMMARY.md` sec 16 diagnosed this mechanism once
("it grew only because the loop was an unrolled Python `for`") and sec 17 fixed it in one harness,
but the fix was never promoted, so every new script re-inherited the bug. `lax.scan` over the
steps takes the same measurement to `9.94 GiB` at `N_P=8` with the residual slope down to
`0.84 GiB/step` -- the stacked carry, which is what BPTT is supposed to cost.

**2. A schedule resolved INSIDE a traced function makes that function un-`jit`-able.**
`driver.bullfrog_schedule` calls `onp.asarray` on a `jnp` result and `driver.subcycle_counts`
feeds its output to `int()`. Both are fine under `jax.grad`, which only traces the differentiated
arguments, and both raise `TracerArrayConversionError` under an active `jit` trace, where every
`jnp` op yields a tracer even on concrete inputs. That is why `hyppm.chunked.run_chunk` is
`jax.grad`-traceable but not `jax.jit`-traceable -- which in turn rules out `pmap` for any chunk
loop built on it. `BullFrogSchedule` is a frozen container of PYTHON floats and ints, resolved
once outside every trace, so a function that takes one is jit-safe by construction.

**3. A weakly-typed Python float and a float64 array are not interchangeable.** In an unrolled
loop `deta_n[i]` is a Python float, which JAX treats as weakly typed and which therefore does not
promote a float32 field. Passed as a `lax.scan` input it must be a real array, and a float64 one
silently promotes the carry -- the scan then fails with `carry input and carry output must have
equal types`, a message that points nowhere near the cause. `run_steps` matches the per-step
scalars to the carry's own dtype automatically.

USAGE. Resolve once, outside any trace; then hand the schedule to the traced function:

    sched = bullfrog.resolve(cosmo, a_ini, 1.0, n_p, dx, cs)      # outside jit

    def body(c, carry):                     # c.ddrift1, c.alpha, ... already in carry dtype
        x, pi, phi, phi_prev = carry
        x_mid = x + c.ddrift1 * pi
        ...
        phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, dx, c.deta, cs, tau, c.m)
        ...
        return x_mid + c.ddrift2 * pi, pi, phi, phi_prev

    carry = bullfrog.run_steps(sched, (x0, pi0, phi0, phi0), body)   # inside jit, if you like

`c.m` is a Python int in every mode, so it can be used as a static scan length inside the body.
`mode="auto"` uses `lax.scan` when it is both possible and worth it, and says so via
`sched.uniform_m_cost` if the caller wants to price it first.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as onp

from . import driver

__all__ = ["StepConsts", "BullFrogSchedule", "resolve", "run_steps"]

# Above this many steps, the unrolled loop's ~2 GiB/step is worth 2-3x the substeps to avoid.
# Below it the loop is both cheaper and exact, so "auto" leaves it alone.
SCAN_FROM_N_STEPS = 4


class StepConsts(NamedTuple):
    """The per-step scalars a BullFrog body needs, already in the carry's dtype.

    `m` is always a PYTHON int so it can serve as a static `field_subcycle` length inside the
    body, in every mode -- that is the property that makes the body mode-agnostic.
    """
    ddrift1: jnp.ndarray
    ddrift2: jnp.ndarray
    alpha: jnp.ndarray
    beta: jnp.ndarray
    deta: jnp.ndarray
    m: int
    index: int


@dataclasses.dataclass(frozen=True)
class BullFrogSchedule:
    """Everything a BullFrog loop needs, as Python scalars -- safe to close over inside `jit`."""
    alpha: tuple
    beta: tuple
    ddrift1: tuple
    ddrift2: tuple
    m_n: tuple
    deta_n: tuple
    all_a: tuple
    all_D: tuple

    @property
    def n_steps(self) -> int:
        return len(self.alpha)

    @property
    def total_substeps(self) -> int:
        return int(sum(self.m_n))

    @property
    def uniform_m_cost(self) -> float:
        """Substep cost factor of making the schedule scan-able, `n_steps * max(m) / sum(m)`.

        `2.30x` at this project's `N_P=8` production schedule, at either RES=384 or RES=512 --
        worth knowing BEFORE choosing a mode, since it is the whole price of `lax.scan` here.
        """
        return self.n_steps * max(self.m_n) / max(self.total_substeps, 1)

    def uniform_m(self) -> "BullFrogSchedule":
        """A copy with one substep count for all steps, preserving each step's ELAPSED time.

        `m -> m_max` and `deta -> m_n deta_n / m_max`, so `m * deta` is unchanged per step and
        only the discretization is refined. Verified against the unrolled loop
        (`investigations/verify_step_scan.py`): forward `1.6e-5` max relative, gradient `9.5e-6`,
        `|grad|` ratio `0.999999`.
        """
        m_max = max(self.m_n)
        return dataclasses.replace(
            self,
            m_n=tuple(m_max for _ in self.m_n),
            deta_n=tuple(m * d / m_max for m, d in zip(self.m_n, self.deta_n)))

    def is_uniform_m(self) -> bool:
        return len(set(self.m_n)) == 1

    def consts(self, i: int, dtype) -> StepConsts:
        """Step `i`'s scalars in `dtype` -- the unrolled path."""
        c = lambda v: jnp.asarray(v, dtype=dtype)
        return StepConsts(c(self.ddrift1[i]), c(self.ddrift2[i]), c(self.alpha[i]),
                          c(self.beta[i]), c(self.deta_n[i]), int(self.m_n[i]), i)


def resolve(cosmo, a_ini, a_end, n_steps, dx, cs, *, safety=0.9, min_m=4,
            dtype_num=64) -> BullFrogSchedule:
    """Resolve a BullFrog schedule to Python scalars. **Call this OUTSIDE any `jit` trace.**

    Wraps `driver.bullfrog_schedule` + `driver.subcycle_counts` unmodified -- the weights and
    substep counts are exactly what every existing caller computes, just frozen into a container
    that can then cross a trace boundary safely.
    """
    s = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, s["all_a"], dx, cs, safety=safety, min_m=min_m)
    return BullFrogSchedule(
        alpha=tuple(float(v) for v in s["alpha"]),
        beta=tuple(float(v) for v in s["beta"]),
        ddrift1=tuple(float(v) for v in s["ddrift1"]),
        ddrift2=tuple(float(v) for v in s["ddrift2"]),
        m_n=tuple(int(v) for v in m_n),
        deta_n=tuple(float(v) for v in deta_n),
        all_a=tuple(float(v) for v in s["all_a"]),
        all_D=tuple(float(v) for v in s["all_D"]))


def _carry_dtype(carry):
    """The dtype the per-step scalars must match so they never promote the carry."""
    leaves = [l for l in jax.tree_util.tree_leaves(carry) if hasattr(l, "dtype")]
    floats = [l.dtype for l in leaves if jnp.issubdtype(l.dtype, jnp.floating)]
    if not floats:
        return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    # the NARROWEST float in the carry: promoting to anything wider changes the carry's type and
    # `lax.scan` rejects that, which is exactly the trap this function exists to remove
    return min(floats, key=lambda d: jnp.dtype(d).itemsize)


def run_steps(schedule: BullFrogSchedule, carry, body: Callable, *, mode: str = "auto",
              checkpoint: bool = True):
    """Run `schedule.n_steps` BullFrog steps of `body(consts, carry) -> carry`.

    :param mode: ``"auto"`` (default) uses ``lax.scan`` when the step count makes the unrolled
        loop's per-step memory growth worth the uniform-`m` substitution, otherwise the unrolled
        loop; ``"scan"`` and ``"loop"`` force one. ``"scan"`` applies `uniform_m()` automatically
        when the schedule is not already uniform -- there is no way to ask for a scan and silently
        get a wrong substep count.
    :param checkpoint: wrap the body in `jax.checkpoint` (recompute in backward). Keep it on;
        it is what makes ONE step's tape the peak in scan mode.
    :return: the final carry.
    """
    if mode not in ("auto", "scan", "loop"):
        raise ValueError(f"mode must be 'auto', 'scan' or 'loop', got {mode!r}")
    if mode == "auto":
        mode = "scan" if schedule.n_steps >= SCAN_FROM_N_STEPS else "loop"

    dtype = _carry_dtype(carry)

    if mode == "loop":
        b = jax.checkpoint(body, static_argnums=0) if checkpoint else body
        for i in range(schedule.n_steps):
            carry = b(schedule.consts(i, dtype), carry)
        return carry

    sched = schedule if schedule.is_uniform_m() else schedule.uniform_m()
    m = int(sched.m_n[0])
    xs = jnp.stack([jnp.asarray(
        [sched.ddrift1[i], sched.ddrift2[i], sched.alpha[i], sched.beta[i], sched.deta_n[i]],
        dtype=dtype) for i in range(sched.n_steps)])

    def scan_body(c, row):
        # `m` and `index` stay Python-level: `m` must be a static `field_subcycle` length, and
        # `index` is only ever used for diagnostics, so neither belongs in the scanned array.
        consts = StepConsts(row[0], row[1], row[2], row[3], row[4], m, -1)
        return body(consts, c), None

    sb = jax.checkpoint(scan_body) if checkpoint else scan_body
    carry, _ = jax.lax.scan(sb, carry, xs)
    return carry
