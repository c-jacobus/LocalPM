"""Reversible-adjoint BullFrog run for a HISTORY-FREE force (GRAVITY_SPLIT_SOLVER.md C3/C4).

The split force A(x) is a pure function of current positions, so a BullFrog step

    x_mid = x + d1 pi ;  pi' = alpha pi + beta A(x_mid) ;  x' = x_mid + d2 pi'

inverts exactly:  x_mid = x' - d2 pi' ;  pi = (pi' - beta A(x_mid)) / alpha ;  x = x_mid - d1 pi.

`run` is a custom_vjp over the whole trajectory. The forward keeps nothing but the final state; the
backward walks the steps in reverse, RECONSTRUCTING each step's state by the inverse above and
applying the step adjoint

    pib1 = pib' + d2 xb' ;  xb_mid = xb' + beta A^T_{x_mid}(pib1) ;  xb = xb_mid ;  pib = alpha pib1 + d1 xb_mid

so the memory is one step's force VJP whatever N_P is (pmwd's adjoint; `jax.checkpoint` +
`lax.scan` would instead stack every step's (x, pi) -- 3.2 GiB per step at 512^3 float32).

W cannot do this: its (phi, phi_prev) carry is history, and the damped recursion's inverse is
exponentially expansive (CLAUDE.md, "chain inversion"). The price here is float32 reconstruction
drift through a chaotic trajectory, which `reconstruction_error` measures.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def make_run(consts, acc):
    """consts: sequence of (ddrift1, ddrift2, alpha, beta) Python floats, one per step.
    acc: x (n, 3) -> A (n, 3), pure. Returns run(x0, pi0) -> (xN, piN) with the reversible VJP."""
    consts = [tuple(float(v) for v in c) for c in consts]

    @jax.jit
    def step(x, pi, d1, d2, al, be):
        x_mid = x + d1 * pi
        pi1 = al * pi + be * acc(x_mid)
        return x_mid + d2 * pi1, pi1

    @jax.jit
    def back(x, pi, xb, pib, d1, d2, al, be):
        x_mid = x - d2 * pi
        A, vjp = jax.vjp(acc, x_mid)
        pi0 = (pi - be * A) / al
        x0 = x_mid - d1 * pi0
        pib1 = pib + d2 * xb
        xb_mid = xb + be * vjp(pib1)[0]
        return x0, pi0, xb_mid, al * pib1 + d1 * xb_mid

    def forward(x, pi):
        for c in consts:
            x, pi = step(x, pi, *c)
        return x, pi

    @jax.custom_vjp
    def run(x0, pi0):
        return forward(x0, pi0)

    def _fwd(x0, pi0):
        xN, piN = forward(x0, pi0)
        return (xN, piN), (xN, piN)

    def backward(xN, piN, xb, pib):
        """The reversible backward alone: (x_N, pi_N, cotangents at N) -> cotangents at 0. Exposed so
        a caller can park x_N, pi_N off-device between its own forward and backward passes."""
        x, pi = xN, piN
        for c in reversed(consts):
            x, pi, xb, pib = back(x, pi, xb, pib, *c)
        return xb, pib

    def _bwd(res, cts):
        return backward(res[0], res[1], cts[0], cts[1])

    run.defvjp(_fwd, _bwd)

    def reconstruction_error(x0, pi0):
        """Max |x0 - reverse(forward(x0))|: the float drift the reversible backward inherits."""
        x, pi = forward(x0, pi0)
        inv = jax.jit(lambda x, pi, d1, d2, al, be: (lambda xm: (lambda p0: (xm - d1 * p0, p0))(
            (pi - be * acc(xm)) / al))(x - d2 * pi))
        for c in reversed(consts):
            x, pi = inv(x, pi, *c)
        return float(jnp.max(jnp.abs(x - x0))), float(jnp.max(jnp.abs(pi - pi0)))

    run.forward, run.backward = forward, backward
    return run, forward, reconstruction_error
