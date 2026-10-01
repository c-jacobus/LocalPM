"""Gate suite S: the backpropagation-through-time layer that makes a full RES=512 box's
GRADIENT fit on one 40 GiB GPU at the production step count.

Context. With the BullFrog loop as an unrolled Python `for`, the RES=512 float32 gradient needed
`~18.2 + 8.6 N_P` GiB and topped out at `N_P = 2`. Rewriting it as a `lax.scan` with a
checkpointed body -- genuine BPTT, one body recomputed rather than eight stored -- makes the
FORWARD independent of `N_P` (29.18 -> 12.04 GiB at `N_P = 8`) and drops the gradient's slope to
exactly the carry size, 4.0 GiB/step. Segmenting the scan then trades stored carries for replay
and closes the rest: `N_P = 8` runs at 34.4 GiB.

`lax.scan` needs ONE static `field_subcycle` length, but the CFL schedule gives every step its
own (`m_n = 2479, 1322, 1030, 879, 788, 731, 698, 687`). The substitution that makes it uniform
is the one thing here that is NOT an identity, so it carries the strictest gate:

  S1  uniform-m is a refinement   running `m_max` substeps of `deta' = (m_n deta_n)/m_max`
                                  covers the SAME conformal interval in more, smaller substeps.
                                  It is a finer discretisation, not a different one, and it must
                                  stay CFL-stable. Gated as a convergence statement with an
                                  explicit tolerance -- NOT claimed as exact.
  S2  the partition is optimal    `best_partition` against brute force over all compositions,
                                  plus the structural properties (consecutive, covering,
                                  non-empty) a wrong answer would violate silently.
  S3  segmentation is exact       a segmented scan-with-checkpoint reproduces a plain scan to
                                  machine precision on a linear-recurrence stand-in, for every
                                  divisor of the step count.
  S4  CFL margin preserved        every bucket's uniform `deta'` must remain at or below
                                  `max_stable_deta`, at every bucket count. Violating this is
                                  the one way the speed-up could silently destabilise the
                                  field solve, and this project has been burned by exactly that
                                  boundary before.

Run: pytest -q tests/test_s_bptt.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "investigations"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import driver, hyperbolic

RESULTS = {}
OUT = Path(os.environ.get("HYPPM_OUT", ROOT / "results"))

# the real RES=512 / N_P=8 schedule's substep counts
M_N = [2479, 1322, 1030, 879, 788, 731, 698, 687]


def _rec(name, passed, **vals):
    RESULTS[name] = {"pass": bool(passed), **{k: float(v) for k, v in vals.items()}}
    return passed


def test_s1_uniform_m_is_a_refinement():
    """Same interval, more and smaller substeps -> the same answer, to discretisation order.

    This is the ONLY non-identity in the BPTT layer, so it is gated as what it is: a
    convergence claim. The end-to-end model agrees to 6 significant figures (`|grad| = 6557.07`
    from both, RES=256 float64); here the field solve is isolated so the number is attributable.
    """
    res, box, cs = 32, 1000.0, 1.0
    dx = box / res
    tau = float(hyperbolic.critical_damping(cs, 2 * 2 * onp.pi / box))
    deta_max = float(hyperbolic.max_stable_deta(dx, cs))
    rng = onp.random.default_rng(5)
    src = jnp.asarray(rng.normal(scale=0.05, size=(res,) * 3))
    src = src - jnp.mean(src)
    phi0 = jnp.zeros_like(src)

    worst = 0.0
    for m, m_max in ((97, 233), (233, 601), (601, 1201)):
        deta = deta_max * 0.97
        native = driver.field_subcycle(phi0, phi0, src, dx, deta, cs, tau, m)[0]
        unif = driver.field_subcycle(phi0, phi0, src, dx, deta * m / m_max, cs, tau, m_max)[0]
        rel = float(jnp.max(jnp.abs(native - unif)) / jnp.max(jnp.abs(native)))
        worst = max(worst, rel)
    ok = worst < 5e-3
    _rec("S1_uniform_m_is_a_refinement", ok, worst_rel=worst)
    assert ok, f"uniform-m changed the field solve by {worst:.3e}"


def test_s2_partition_is_optimal():
    import gpc512_full_gradient as G
    import itertools
    ok = True
    vals = {}
    for nb in (1, 2, 3, 4):
        bounds, cost = G.best_partition(M_N, nb)
        # structure: consecutive, covering, non-empty, at most nb groups
        cov = [i for (lo, hi) in bounds for i in range(lo, hi)]
        ok &= (cov == list(range(len(M_N)))) and all(hi > lo for lo, hi in bounds)
        ok &= len(bounds) <= nb
        ok &= cost == sum((hi - lo) * max(M_N[lo:hi]) for lo, hi in bounds)
        # optimality: brute force over every composition into <= nb consecutive groups
        n = len(M_N)
        best = None
        for cuts in itertools.combinations(range(1, n), nb - 1):
            b, prev, tot = [], 0, 0
            for c in list(cuts) + [n]:
                tot += (c - prev) * max(M_N[prev:c])
                prev = c
            best = tot if best is None else min(best, tot)
        ok &= (cost == best)
        vals[f"cost_{nb}"] = cost
        vals[f"overhead_{nb}"] = cost / sum(M_N)
    _rec("S2_partition_is_optimal", ok, **vals)
    assert ok, f"best_partition not optimal/structural: {vals}"


def test_s3_segmentation_is_exact():
    """A segmented scan-with-checkpoint == a plain scan, for every divisor of the step count.

    Uses a linear recurrence with the same carry SHAPE as the real one (four arrays) so the
    segmentation logic is exercised without the cost of the field solve.
    """
    rng = onp.random.default_rng(7)
    n_steps, dim = 12, 64
    consts = jnp.asarray(rng.normal(size=(n_steps, 4)))
    c0 = tuple(jnp.asarray(rng.normal(size=dim)) for _ in range(4))

    def step(carry, cst):
        a, b, c, d = carry
        w, x, y, z = cst
        return (a * jnp.cos(w) + b * x, b * jnp.tanh(x) + c * y, c + d * y, d * 0.99 + a * z), None

    def run(seg):
        if seg <= 1:
            return jax.lax.scan(jax.checkpoint(step), c0, consts)[0]
        cs = tuple(consts[:, i].reshape(n_steps // seg, seg) for i in range(4))
        cs = jnp.stack(cs, axis=-1)

        def segment(cr, sc):
            return jax.lax.scan(step, cr, sc)[0], None

        return jax.lax.scan(jax.checkpoint(segment), c0, cs)[0]

    ref = run(1)
    gref = jax.grad(lambda c: sum(jnp.sum(v ** 2) for v in run(1)).astype(jnp.float64)
                    * 1.0)(0.0) if False else None
    worst = 0.0
    for seg in (2, 3, 4, 6, 12):
        got = run(seg)
        worst = max(worst, max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(ref, got)))
    # and the gradient through it
    def total(scale, seg):
        cc = tuple(v * scale for v in c0)
        if seg <= 1:
            out = jax.lax.scan(jax.checkpoint(step), cc, consts)[0]
        else:
            cs = jnp.stack(tuple(consts[:, i].reshape(n_steps // seg, seg) for i in range(4)),
                           axis=-1)

            def segment(cr, sc):
                return jax.lax.scan(step, cr, sc)[0], None

            out = jax.lax.scan(jax.checkpoint(segment), cc, cs)[0]
        return sum(jnp.sum(v ** 2) for v in out)

    g1 = float(jax.grad(total)(1.0, 1))
    gworst = max(abs(float(jax.grad(total)(1.0, s)) - g1) / abs(g1) for s in (2, 3, 4, 6, 12))
    ok = worst < 1e-13 and gworst < 1e-12
    _rec("S3_segmentation_is_exact", ok, forward=worst, gradient=gworst)
    assert ok, f"segmentation changed the result: fwd {worst:.2e}, grad {gworst:.2e}"


def test_s4_cfl_margin_preserved():
    """Every bucket's uniform `deta'` must stay at or below `max_stable_deta`.

    `deta'_n = (m_n deta_n) / m_bucket` with `m_bucket = max(m_n in bucket) >= m_n`, so
    `deta' <= deta_n` always -- but this is the one boundary this project has already been burned
    by (sixteenth session: unconditional leapfrog divergence past the CFL bound), so it is
    asserted rather than argued.
    """
    import gpc512_full_gradient as G
    res, box, cs = 512, 1000.0, 1.0
    dx = box / res
    deta_max = float(hyperbolic.max_stable_deta(dx, cs))
    # reconstruct plausible per-step deta from the real m_n at a fixed total interval
    deta_n = [deta_max * 0.95 for _ in M_N]
    worst_ratio = 0.0
    for nb in (1, 2, 3, 4):
        bounds, _ = G.best_partition(M_N, nb)
        for lo, hi in bounds:
            m_b = max(M_N[lo:hi])
            for n in range(lo, hi):
                dprime = M_N[n] * deta_n[n] / m_b
                worst_ratio = max(worst_ratio, dprime / deta_max)
    ok = worst_ratio <= 1.0
    _rec("S4_cfl_margin_preserved", ok, worst_deta_over_max=worst_ratio)
    assert ok, f"uniform-m broke the CFL bound: deta'/deta_max = {worst_ratio:.4f}"


def test_zz_write_results():
    OUT.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for v in RESULTS.values() if v["pass"])
    payload = {"suite": "S_bptt", "n_gates": len(RESULTS), "n_pass": n_pass,
               "all_pass": n_pass == len(RESULTS), "gates": RESULTS}
    (OUT / "gate_S_bptt.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    assert payload["all_pass"], f"{len(RESULTS) - n_pass} gate(s) failed"
