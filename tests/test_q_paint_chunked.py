"""Gate suite Q: the chunking, resolution-restriction and non-interference properties the
paint layer needs before it can be promoted out of `investigations/`.

Suite P (`test_p_paint_layer.py`) gated the numerics -- forward, both VJPs, mass conservation,
the no-discrete-imaging property, rank behaviour, the schedule and the log-det. It deliberately
left four things ungated, named in `PAINT_SPEED.md` sec 10 as blockers for promotion:

  Q1  chunk invariance, forward     `scatter_multi_flat`'s `chunk` argument bounds the size of
                                    the `(n, 27)` intermediates. It is documented as changing
                                    nothing about the result; suite P exercised it but never
                                    ASSERTED that, and every large-box run depends on it.
  Q2  chunk invariance, gradient    the same for both VJPs -- the chunk loop is a Python `for`
                                    over `.at[].add()`, so the backward accumulates in a
                                    different order and is the half more likely to drift.
  Q3  chunk invariance, end to end  the full `deposit_los_svd_multi` (scatter + LOS stencil),
                                    which is what the forward model actually calls.
  Q4  order restriction enforced    the shared-stencil path is TSC-only by construction. A
                                    promoted primitive must REFUSE `worder != 3` at the API
                                    boundary, not silently deposit with the wrong kernel.
  Q5  memory ceiling documented     the `(n, 27)` intermediates are what OOM'd the phase-sheet
                                    experiment at 46.4 GiB. Gate the two claims a caller needs:
                                    peak scales linearly in `chunk` (not in `n`), and the
                                    per-resolution particle limit is a measured number.
  Q6  force solve untouched         none of these files may perturb `hyppm.hyperbolic` /
                                    `hyppm.driver`. This project monkey-patches module globals
                                    as an established technique, so "it doesn't, by inspection"
                                    is not good enough -- capture the force solve's own output
                                    before the import and re-check it after.

Run: pytest -q tests/test_q_paint_chunked.py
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

RESULTS = {}
OUT = Path(os.environ.get("HYPPM_OUT", ROOT / "results"))


def _rec(name, passed, **vals):
    RESULTS[name] = {"pass": bool(passed), **{k: float(v) for k, v in vals.items()}}
    return passed


# -- Q6 needs a pre-import baseline, so take it at module load, before the paint layer lands.
from hyppm import hyperbolic as _hyp, operators as _ops

_RNG0 = onp.random.default_rng(20260911)
_R0, _DX0 = 16, 1000.0 / 16
_PHI0 = jnp.asarray(_RNG0.normal(size=(_R0,) * 3))
_PHP0 = jnp.asarray(_RNG0.normal(size=(_R0,) * 3))
_DEL0 = jnp.asarray(_RNG0.normal(size=(_R0,) * 3))
_DETA0 = _hyp.max_stable_deta(_DX0, 1.0)
_STEP_ARGS = (_PHI0, _PHP0, _DEL0, _DX0, _DETA0, 1.0, 2.0 * 2.0 * onp.pi / 1000.0)
_STEP_BASELINE = _hyp.step(*_STEP_ARGS)
_LAP_BASELINE = _ops.apply_laplacian(_PHI0, _DX0)
_DETA_BASELINE = float(_DETA0)


@pytest.fixture(scope="module")
def deposit():
    # the PROMOTED modules, not the `investigations/` shims that now re-export them
    from hyppm import paint as pd
    from hyppm import paint_scatter as psm
    return pd, psm


@pytest.fixture(scope="module")
def cloud():
    """A particle cloud with a deliberately awkward count: prime, so no chunk size divides it."""
    rng = onp.random.default_rng(7)
    n, res, box = 65_537, 32, 1000.0
    pos = jnp.asarray(rng.uniform(0.0, box, size=(n, 3)))
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=n))
    sig = jnp.asarray(rng.uniform(2.0, 40.0, size=n))
    return pos, w, sig, res, box


# ---------------------------------------------------------------- Q1, Q2: chunk invariance
def test_q1_chunk_invariance_forward(deposit, cloud):
    _pd, psm = deposit
    pos, w, _sig, res, box = cloud
    n = pos.shape[0]
    chans = jnp.stack([w, w * 0.3, w * -1.7], axis=-1)
    ref = psm.scatter_multi_flat(pos, chans, res, box, chunk=None)
    worst, worst_chunk = 0.0, None
    # sizes that divide nothing (n is prime), one bigger than n, one of 1024, one of exactly n
    for c in (1024, 4096, 20_000, n, n + 1):
        got = psm.scatter_multi_flat(pos, chans, res, box, chunk=c)
        e = float(jnp.max(jnp.abs(got - ref)) / jnp.max(jnp.abs(ref)))
        if e > worst:
            worst, worst_chunk = e, c
    # float64 reassociation of an .at[].add() accumulation; not bit-identical, but must be
    # at the roundoff floor of the accumulated mass, not merely "small".
    ok = worst < 1e-14
    _rec("Q1_chunk_invariance_forward", ok, worst_rel=worst, worst_chunk=worst_chunk or 0,
         n_particles=n)
    assert ok, f"forward changed with chunk: {worst:.3e} at chunk={worst_chunk}"


def test_q2_chunk_invariance_gradient(deposit, cloud):
    _pd, psm = deposit
    pos, w, _sig, res, box = cloud
    n = pos.shape[0]
    rng = onp.random.default_rng(11)
    ct = jnp.asarray(rng.normal(size=(3, res, res, res)))

    def loss(p, ww, chunk):
        chans = jnp.stack([ww, ww * 0.3, ww * -1.7], axis=-1)
        return jnp.sum(ct * psm.scatter_multi_flat(p, chans, res, box, chunk=chunk))

    gp_ref, gw_ref = jax.grad(loss, argnums=(0, 1))(pos, w, None)
    worst_p = worst_w = 0.0
    for c in (1024, 20_000, n):
        gp, gw = jax.grad(loss, argnums=(0, 1))(pos, w, c)
        worst_p = max(worst_p, float(jnp.max(jnp.abs(gp - gp_ref)) / jnp.max(jnp.abs(gp_ref))))
        worst_w = max(worst_w, float(jnp.max(jnp.abs(gw - gw_ref)) / jnp.max(jnp.abs(gw_ref))))
    ok = worst_p < 1e-13 and worst_w < 1e-13
    _rec("Q2_chunk_invariance_gradient", ok, worst_grad_pos=worst_p, worst_grad_weight=worst_w)
    assert ok, f"gradient changed with chunk: pos {worst_p:.3e}, weight {worst_w:.3e}"


def test_q3_chunk_invariance_end_to_end(deposit, cloud):
    """The whole `deposit_los_svd_multi` -- scatter plus the LOS stencil convolution."""
    pd, _psm = deposit
    pos, w, sig, res, box = cloud
    dx = box / res
    basis = pd.build_los_svd_basis(onp.asarray(sig), dx, n_cells=20, n_modes=5)
    ref = pd.deposit_los_svd_multi(pos, w, sig, res, box, basis, chunk=None)
    worst = 0.0
    for c in (2048, 33_000):
        got = pd.deposit_los_svd_multi(pos, w, sig, res, box, basis, chunk=c)
        worst = max(worst, float(jnp.max(jnp.abs(got - ref)) / jnp.max(jnp.abs(ref))))
    # and the mass must still be conserved exactly under chunking
    mass_ref = float(jnp.sum(ref))
    mass_chunked = float(jnp.sum(
        pd.deposit_los_svd_multi(pos, w, sig, res, box, basis, chunk=2048)))
    dmass = abs(mass_chunked - mass_ref) / abs(mass_ref)
    ok = worst < 1e-14 and dmass < 1e-14
    _rec("Q3_chunk_invariance_end_to_end", ok, worst_rel=worst, mass_drift=dmass)
    assert ok, f"deposit changed with chunk: {worst:.3e}, mass {dmass:.3e}"


# ---------------------------------------------------------------- Q4: order restriction
def test_q4_order_restriction_enforced(deposit, cloud):
    """TSC-only must be refused at the boundary, not silently deposited with another kernel."""
    pd, _psm = deposit
    pos, w, sig, res, box = cloud
    dx = box / res
    basis = pd.build_los_svd_basis(onp.asarray(sig[:4096]), dx, n_cells=20, n_modes=3)
    refused = []
    for worder in (1, 2, 4, 5):
        try:
            pd.deposit_los_svd_multi(pos[:64], w[:64], sig[:64], res, box, basis, worder=worder)
            refused.append(False)
        except ValueError:
            refused.append(True)
    # ... and worder=3 must still work
    ok3 = True
    try:
        pd.deposit_los_svd_multi(pos[:64], w[:64], sig[:64], res, box, basis, worder=3)
    except Exception:
        ok3 = False
    ok = all(refused) and ok3
    _rec("Q4_order_restriction_enforced", ok, n_refused=sum(refused), n_tested=len(refused),
         tsc_accepted=float(ok3))
    assert ok, f"worder guard: refused={refused}, tsc_ok={ok3}"


# ---------------------------------------------------------------- Q5: memory ceiling
def test_q5_memory_ceiling(deposit):
    """Two claims a caller needs: peak is set by `chunk`, not `n`; and the limit is a number.

    Measured by compiling, not executing -- this project's established
    `jax.jit(f).lower().compile().memory_analysis()` technique, so the gate costs no GPU memory
    and cannot itself OOM.
    """
    _pd, psm = deposit
    res, box, n = 64, 1000.0, 2_000_000
    pos = jnp.zeros((n, 3))
    chans = jnp.zeros((n, 6))

    def peak_bytes(chunk):
        f = jax.jit(lambda p, c: jnp.sum(
            psm.scatter_multi_flat(p, c, res, box, chunk=chunk) ** 2))
        m = f.lower(pos, chans).compile().memory_analysis()
        return float(m.temp_size_in_bytes)

    p_full = peak_bytes(None)
    p_half = peak_bytes(n // 2)
    p_qtr = peak_bytes(n // 4)
    # linear in chunk: halving the chunk must roughly halve the transient, and it must NOT be
    # within noise of the unchunked figure.
    ratio_half = p_half / p_full
    ratio_qtr = p_qtr / p_full
    # documented ceiling: bytes per particle in the unchunked path, and the implied n_max for a
    # 40 GiB device with ~30 GiB usable after the meshes and the model's own state.
    bytes_per_particle = p_full / n
    n_max_30gib = 30.0 * 1024 ** 3 / bytes_per_particle
    ok = (ratio_half < 0.75) and (ratio_qtr < ratio_half) and (bytes_per_particle > 0)
    _rec("Q5_memory_ceiling", ok, peak_full_gib=p_full / 1024 ** 3,
         peak_half_gib=p_half / 1024 ** 3, peak_quarter_gib=p_qtr / 1024 ** 3,
         ratio_half=ratio_half, ratio_quarter=ratio_qtr,
         bytes_per_particle=bytes_per_particle, n_max_at_30gib=n_max_30gib)
    assert ok, f"chunk does not bound peak memory: {ratio_half:.3f}, {ratio_qtr:.3f}"


# ---------------------------------------------------------------- Q6: non-interference
def test_q6_force_solve_untouched(deposit):
    """The paint layer must not perturb the validated force solve, by import or otherwise."""
    _pd, _psm = deposit
    from hyppm import paint, paint_scatter, dispersion   # noqa: F401
    from hyppm.inference import smooth_step_schedule            # noqa: F401  -- the one file that imports hyppm
    import ladder_prolong                  # noqa: F401
    import paint_stochastic                # noqa: F401

    after = _hyp.step(*_STEP_ARGS)
    base = _STEP_BASELINE if isinstance(_STEP_BASELINE, tuple) else (_STEP_BASELINE,)
    aft = after if isinstance(after, tuple) else (after,)
    d_step = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(aft, base))
    d_lap = float(jnp.max(jnp.abs(_ops.apply_laplacian(_PHI0, _DX0) - _LAP_BASELINE)))
    d_cfl = abs(float(_hyp.max_stable_deta(_DX0, 1.0)) - _DETA_BASELINE)
    ok = (d_step == 0.0) and (d_lap == 0.0) and (d_cfl == 0.0)
    _rec("Q6_force_solve_untouched", ok, step_drift=d_step, laplacian_drift=d_lap,
         cfl_drift=d_cfl)
    assert ok, f"force solve perturbed by import: step {d_step}, lap {d_lap}, cfl {d_cfl}"


# ---------------------------------------------------------------- Q7, Q8: the hand-derived VJP
def test_q7_custom_vjp_agrees(deposit, cloud):
    """`paint_scatter_vjp` is a HAND-DERIVED gradient, so it is gated against the autodiff path
    it replaces -- forward and both VJPs, at several chunk sizes."""
    _pd, psm = deposit
    from hyppm.paint_scatter_vjp import scatter_multi_vjp
    pos, w, _sig, res, box = cloud
    n = pos.shape[0]
    chans = jnp.stack([w, w * 0.3, w * -1.7, w * 2.1], axis=-1)
    rng = onp.random.default_rng(23)
    ct = jnp.asarray(rng.normal(size=(4, res, res, res)))
    ref = psm.scatter_multi_flat(pos, chans, res, box)
    e_fwd = e_p = e_w = 0.0
    for c in (2048, 20_000, n):
        got = scatter_multi_vjp(pos, chans, res, box, chunk=c)
        e_fwd = max(e_fwd, float(jnp.max(jnp.abs(got - ref)) / jnp.max(jnp.abs(ref))))

        def La(p, ww):
            return jnp.sum(ct * psm.scatter_multi_flat(p, ww, res, box))

        def Lb(p, ww, cc=c):
            return jnp.sum(ct * scatter_multi_vjp(p, ww, res, box, chunk=cc))

        ga = jax.grad(La, argnums=(0, 1))(pos, chans)
        gb = jax.grad(Lb, argnums=(0, 1))(pos, chans)
        e_p = max(e_p, float(jnp.max(jnp.abs(ga[0] - gb[0])) / jnp.max(jnp.abs(ga[0]))))
        e_w = max(e_w, float(jnp.max(jnp.abs(ga[1] - gb[1])) / jnp.max(jnp.abs(ga[1]))))
    ok = e_fwd < 1e-14 and e_p < 1e-13 and e_w < 1e-13
    _rec("Q7_custom_vjp_agrees", ok, fwd=e_fwd, grad_pos=e_p, grad_weight=e_w)
    assert ok, f"custom_vjp disagrees: fwd {e_fwd:.2e}, pos {e_p:.2e}, w {e_w:.2e}"


def test_q8_custom_vjp_vs_discodj(deposit, cloud):
    """...and, one level deeper, against DISCO-DJ itself, the way Gate P1 does for the autodiff
    path -- a hand-derived rule should not be validated only against another of our own."""
    from discodj.core.scatter_and_gather import scatter as dj_scatter
    from hyppm.paint_scatter_vjp import scatter_multi_vjp
    pos, w, _sig, res, box = cloud
    n = pos.shape[0]
    rng = onp.random.default_rng(31)
    ct = jnp.asarray(rng.normal(size=(res, res, res)))
    w1 = w.reshape(-1, 1)

    def Ldj(p, ww):
        return jnp.sum(ct * dj_scatter(jnp.zeros((res,) * 3), p, n, res, box, dtype_num=64,
                                       worder=3, weight=ww))

    def Lcv(p, ww):
        return jnp.sum(ct * scatter_multi_vjp(p, ww, res, box, chunk=8192)[0])

    f_dj = float(Ldj(pos, w1)); f_cv = float(Lcv(pos, w1))
    e_f = abs(f_dj - f_cv) / abs(f_dj)
    gdj = jax.grad(Ldj, argnums=(0, 1))(pos, w1)
    gcv = jax.grad(Lcv, argnums=(0, 1))(pos, w1)
    e_p = float(jnp.max(jnp.abs(gdj[0] - gcv[0])) / jnp.max(jnp.abs(gdj[0])))
    e_w = float(jnp.max(jnp.abs(gdj[1] - gcv[1])) / jnp.max(jnp.abs(gdj[1])))
    ok = e_f < 1e-13 and e_p < 1e-9 and e_w < 1e-13
    _rec("Q8_custom_vjp_vs_discodj", ok, fwd=e_f, grad_pos=e_p, grad_weight=e_w)
    assert ok, f"custom_vjp vs DISCO-DJ: fwd {e_f:.2e}, pos {e_p:.2e}, w {e_w:.2e}"


def test_zz_write_results():
    OUT.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for v in RESULTS.values() if v["pass"])
    payload = {"suite": "Q_paint_chunked", "n_gates": len(RESULTS), "n_pass": n_pass,
               "all_pass": n_pass == len(RESULTS), "gates": RESULTS}
    (OUT / "gate_Q_paint_chunked.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    assert payload["all_pass"], f"{len(RESULTS) - n_pass} gate(s) failed"
