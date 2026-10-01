"""Gate suite R: the two fused, hand-differentiated primitives built to make a full RES=512
box fit on one 40 GiB GPU with gradients and production systematics.

Both are `custom_vjp`s with hand-derived rules, so both are gated the way suite Q gates
`paint_scatter_vjp`: against the implementation they replace AND, where one exists, against
DISCO-DJ itself.

  R1  fused deposit, forward       `paint_fused.deposit_los_fused` vs
                                   `paint.deposit_los_svd_multi` -- same numbers, one mesh out.
  R2  fused deposit, ALL THREE     d/dpos, d/dweight, d/dsigma. `sigma` is the one the unfused
      VJPs                         path never had to differentiate cleanly, and its derivative
                                   runs through a piecewise-linear interpolant whose slope is
                                   ZERO outside the sigma grid -- gated explicitly, including
                                   samples off both ends of the grid.
  R3  fused deposit, weight sign   the HEFT weight is bias-weighted and passes through zero. A
                                   first draft recovered `f_c(sigma)` as `chan_c / w`, which is
                                   undefined exactly there; this gate uses a signed weight with
                                   exact zeros so that mistake cannot come back.
  R4  fused gather vs DISCO-DJ     `paint_gather.gather_multi` forward and both VJPs against
                                   DISCO-DJ's own `gather`, one call per channel.
  R5  short_range_acceleration     the production call `kernelsplit.short_range_acceleration`
                                   vs `short_range_acceleration_lowmem`, forward and gradient.
  R6  chunk invariance             both primitives, forward and every VJP, over chunk sizes
                                   that do not divide the (prime) particle count.
  R7  backward is smaller          the fused + `lax.scan` deposit's backward TEMP against the
                                   unfused path's, at a resolution where per-particle arrays
                                   dominate. See the test for two earlier versions of this gate
                                   whose stated property turned out to be vacuous and then
                                   false; the note there is the useful part.
  R8  scan == Python loop          numerically identical, including on padded chunks.
  R9  the LOS conv is a circulant  the GEMM form vs the roll form, and its adjoint.

Run: pytest -q tests/test_r_paint_fused.py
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


def _rel(a, b):
    d = float(jnp.max(jnp.abs(a - b)))
    s = float(jnp.max(jnp.abs(a)))
    return d / s if s > 0 else d


@pytest.fixture(scope="module")
def setup():
    from hyppm.paint import build_los_svd_basis
    rng = onp.random.default_rng(4)
    n, res, box = 30_011, 24, 100.0                      # n prime
    pos = jnp.asarray(rng.uniform(0, box, size=(n, 3)))
    w = jnp.asarray(rng.normal(size=n))
    w = w.at[::97].set(0.0)                              # exact zeros, for R3
    sig = jnp.asarray(rng.uniform(0.3, 9.0, size=n))
    basis = build_los_svd_basis(onp.asarray(sig[:20_000]), box / res, n_cells=20, n_modes=5)
    ct = jnp.asarray(rng.normal(size=(res,) * 3))
    return pos, w, sig, res, box, basis, ct


def test_r1_fused_forward(setup):
    from hyppm.paint import deposit_los_svd_multi
    from hyppm.paint_fused import deposit_los_fused
    pos, w, sig, res, box, basis, _ct = setup
    a = deposit_los_svd_multi(pos, w.reshape(-1, 1), sig, res, box, basis)
    b = deposit_los_fused(pos, w, sig, res, box, basis, 2, 4096)
    e = _rel(a, b)
    ok = e < 1e-14
    _rec("R1_fused_forward", ok, rel=e)
    assert ok, f"fused forward differs: {e:.3e}"


def test_r2_fused_all_three_vjps(setup):
    from hyppm.paint import deposit_los_svd_multi
    from hyppm.paint_fused import deposit_los_fused
    pos, w, sig, res, box, basis, ct = setup

    def La(p, ww, ss):
        return jnp.sum(ct * deposit_los_svd_multi(p, ww.reshape(-1, 1), ss, res, box, basis))

    def Lb(p, ww, ss):
        return jnp.sum(ct * deposit_los_fused(p, ww, ss, res, box, basis, 2, 4096))

    ga = jax.grad(La, (0, 1, 2))(pos, w, sig)
    gb = jax.grad(Lb, (0, 1, 2))(pos, w, sig)
    e = [_rel(x, y) for x, y in zip(ga, gb)]
    ok = all(v < 1e-12 for v in e)
    _rec("R2_fused_all_three_vjps", ok, grad_pos=e[0], grad_weight=e[1], grad_sigma=e[2])
    assert ok, f"fused VJPs differ: {e}"


def test_r3_sigma_off_grid_and_zero_weight(setup):
    """sigma outside the basis grid (interp CLAMPS -> slope 0) and weights that are exactly 0."""
    from hyppm.paint import deposit_los_svd_multi
    from hyppm.paint_fused import deposit_los_fused
    pos, w, sig, res, box, basis, ct = setup
    sg = basis[4]
    lo, hi = float(sg[0]), float(sg[-1])
    sig2 = sig.at[::11].set(lo - 5.0).at[::13].set(hi + 5.0)   # off BOTH ends

    def La(p, ww, ss):
        return jnp.sum(ct * deposit_los_svd_multi(p, ww.reshape(-1, 1), ss, res, box, basis))

    def Lb(p, ww, ss):
        return jnp.sum(ct * deposit_los_fused(p, ww, ss, res, box, basis, 2, 4096))

    fa = deposit_los_svd_multi(pos, w.reshape(-1, 1), sig2, res, box, basis)
    fb = deposit_los_fused(pos, w, sig2, res, box, basis, 2, 4096)
    ga = jax.grad(La, (0, 1, 2))(pos, w, sig2)
    gb = jax.grad(Lb, (0, 1, 2))(pos, w, sig2)
    e_f = _rel(fa, fb)
    e = [_rel(x, y) for x, y in zip(ga, gb)]
    n_zero = int(jnp.sum(w == 0.0))
    ok = e_f < 1e-14 and all(v < 1e-12 for v in e) and n_zero > 0
    _rec("R3_sigma_off_grid_and_zero_weight", ok, fwd=e_f, grad_pos=e[0], grad_weight=e[1],
         grad_sigma=e[2], n_zero_weight=n_zero)
    assert ok, f"off-grid sigma / zero weight: fwd {e_f:.2e}, grads {e}"


def test_r4_gather_vs_discodj(setup):
    from discodj.core.scatter_and_gather import gather as dj_gather
    from hyppm.paint_gather import gather_multi
    pos, _w, _sig, res, box, _basis, _ct = setup
    n, C = pos.shape[0], 3
    rng = onp.random.default_rng(9)
    mesh = jnp.asarray(rng.normal(size=(C, res, res, res)))
    ctg = jnp.asarray(rng.normal(size=(n, C)))

    def La(mm, pp):
        return jnp.sum(ctg * jnp.stack(
            [dj_gather(mm[c], pp, n, res, box, dtype_num=64, worder=3).reshape(-1)
             for c in range(C)], axis=-1))

    def Lb(mm, pp):
        return jnp.sum(ctg * gather_multi(mm, pp, res, box, 4096))

    a = jnp.stack([dj_gather(mesh[c], pos, n, res, box, dtype_num=64, worder=3).reshape(-1)
                   for c in range(C)], axis=-1)
    b = gather_multi(mesh, pos, res, box, 4096)
    ga = jax.grad(La, (0, 1))(mesh, pos)
    gb = jax.grad(Lb, (0, 1))(mesh, pos)
    e_f, e_m, e_p = _rel(a, b), _rel(ga[0], gb[0]), _rel(ga[1], gb[1])
    # the position tolerance is looser by design: DISCO-DJ's analytic position gradient uses
    # jnp.sign(pos - neighbour), a different (and at an exact grid point, degenerate) route to
    # the same derivative -- this project already documented that edge case.
    ok = e_f < 1e-13 and e_m < 1e-13 and e_p < 1e-9
    _rec("R4_gather_vs_discodj", ok, fwd=e_f, grad_mesh=e_m, grad_pos=e_p)
    assert ok, f"gather vs DISCO-DJ: {e_f:.2e}, {e_m:.2e}, {e_p:.2e}"


def test_r5_short_range_acceleration(setup):
    from hyppm import kernelsplit
    from hyppm.paint_gather import short_range_acceleration_lowmem
    pos, _w, _sig, res, box, _basis, _ct = setup
    rng = onp.random.default_rng(17)
    phi = jnp.asarray(rng.normal(size=(res,) * 3))
    dx = box / res
    ctp = jnp.asarray(rng.normal(size=(pos.shape[0], 3)))

    def La(ph, p):
        return jnp.sum(ctp * kernelsplit.short_range_acceleration(ph, p, dx, box, res,
                                                                  dtype_num=64, worder=3))

    def Lb(ph, p):
        return jnp.sum(ctp * short_range_acceleration_lowmem(ph, p, dx, box, res, chunk=4096))

    a = kernelsplit.short_range_acceleration(phi, pos, dx, box, res, dtype_num=64, worder=3)
    b = short_range_acceleration_lowmem(phi, pos, dx, box, res, chunk=4096)
    ga = jax.grad(La, (0, 1))(phi, pos)
    gb = jax.grad(Lb, (0, 1))(phi, pos)
    e_f, e_phi, e_p = _rel(a, b), _rel(ga[0], gb[0]), _rel(ga[1], gb[1])
    ok = e_f < 1e-13 and e_phi < 1e-13 and e_p < 1e-9
    _rec("R5_short_range_acceleration", ok, fwd=e_f, grad_phi=e_phi, grad_pos=e_p)
    assert ok, f"short_range_acceleration: {e_f:.2e}, {e_phi:.2e}, {e_p:.2e}"


def test_r6_chunk_invariance(setup):
    from hyppm.paint_fused import deposit_los_fused
    from hyppm.paint_gather import gather_multi
    pos, w, sig, res, box, basis, ct = setup
    n = pos.shape[0]
    ref = deposit_los_fused(pos, w, sig, res, box, basis, 2, None)
    gref = jax.grad(lambda p, ww, ss: jnp.sum(
        ct * deposit_los_fused(p, ww, ss, res, box, basis, 2, None)), (0, 1, 2))(pos, w, sig)
    worst_f = worst_g = 0.0
    for c in (1024, 7_000, n, n + 1):
        worst_f = max(worst_f, _rel(ref, deposit_los_fused(pos, w, sig, res, box, basis, 2, c)))
        gc_ = jax.grad(lambda p, ww, ss, cc=c: jnp.sum(
            ct * deposit_los_fused(p, ww, ss, res, box, basis, 2, cc)), (0, 1, 2))(pos, w, sig)
        worst_g = max(worst_g, max(_rel(x, y) for x, y in zip(gref, gc_)))
    rng = onp.random.default_rng(21)
    mesh = jnp.asarray(rng.normal(size=(3, res, res, res)))
    gref2 = gather_multi(mesh, pos, res, box, None)
    worst_gm = max(_rel(gref2, gather_multi(mesh, pos, res, box, c))
                   for c in (1024, 7_000, n))
    ok = worst_f < 1e-14 and worst_g < 1e-13 and worst_gm < 1e-14
    _rec("R6_chunk_invariance", ok, deposit_fwd=worst_f, deposit_grad=worst_g,
         gather_fwd=worst_gm)
    assert ok, f"chunk invariance: {worst_f:.2e}, {worst_g:.2e}, {worst_gm:.2e}"


def test_r7_scan_backward_is_smaller(setup):
    """The property that is actually true, after two wrong guesses at what it was.

    Guess 1 was "the fused interface is smaller" -- vacuous: both primitives take
    `(pos, weight, sigma)` and return one mesh, so both reported 1.00x and the gate could not
    fail. Guess 2 was "the fused backward grows more slowly in channel count" -- measured FALSE
    (fused 1.45x vs unfused 1.35x from rank 3 to rank 7 at res=64, and the same at res=96): the
    fused backward holds `ct_all`, one adjoint-convolved cotangent mesh PER CHANNEL, so it grows
    linearly in C just as the unfused path's channel meshes do.

    What is true, and is the whole point, is the ABSOLUTE size once the chunk loop is a
    `lax.scan` rather than a Python loop. Measured backward temp:

        res=64   unfused 0.125   fused-loop 0.164   fused-scan 0.047  GiB
        res=96   unfused 0.428   fused-loop 0.554   fused-scan 0.151  GiB

    Note the middle column: FUSING ALONE IS A REGRESSION. A Python chunk loop unrolls into the
    graph, so its bodies' live ranges may overlap and the fused version's extra per-channel
    passes make that worse. It is fusion PLUS scan that wins, and this gate is written to fail if
    a future edit reverts either half.
    """
    from hyppm.paint import build_los_svd_basis, deposit_los_svd_multi
    from hyppm.paint_fused_scan import deposit_los_fused_scan
    res, box = 96, 375.0
    n = res ** 3
    rng = onp.random.default_rng(77)
    p = jnp.asarray(rng.uniform(0, box, size=(n, 3)))
    ww = jnp.asarray(rng.normal(size=n))
    ss = jnp.asarray(rng.uniform(0.3, 9.0, size=n))
    b = build_los_svd_basis(onp.asarray(ss[:20_000]), box / res, n_cells=20, n_modes=5)

    def temp_gib(fn):
        g = jax.jit(jax.grad(lambda a, bb, cc: jnp.sum(fn(a, bb, cc) ** 2), argnums=(0, 1, 2)))
        return g.lower(p, ww, ss).compile().memory_analysis().temp_size_in_bytes / 2 ** 30

    t_un = temp_gib(lambda a, bb, cc: deposit_los_svd_multi(a, bb.reshape(-1, 1), cc, res, box,
                                                            b, chunk=n // 4))
    t_sc = temp_gib(lambda a, bb, cc: deposit_los_fused_scan(a, bb, cc, res, box, b, 2, n // 4))
    ratio = t_sc / t_un
    ok = ratio < 0.6
    _rec("R7_scan_backward_is_smaller", ok, unfused_gib=t_un, fused_scan_gib=t_sc, ratio=ratio)
    assert ok, f"fused+scan backward not materially smaller: {ratio:.3f}x of unfused"


def test_r8_scan_variant_matches(setup):
    """`paint_fused_scan` -- the `lax.scan`-chunked variant -- must be numerically identical to
    the Python-loop one, forward and all three VJPs, including on a padded (non-dividing) chunk.

    The scan version pads the particle list up to a whole number of chunks with ZERO-WEIGHT
    entries. That is exactly (not approximately) safe -- the deposit is linear in the weight and
    every position derivative carries a factor `chan_c = w f_c(sigma)` -- but "exactly safe by
    argument" is what a gate is for, so the fixture's particle count is PRIME and the chunk
    sizes here deliberately do not divide it.
    """
    from hyppm.paint_fused import deposit_los_fused
    from hyppm.paint_fused_scan import deposit_los_fused_scan
    pos, w, sig, res, box, basis, ct = setup
    worst_f = worst_g = 0.0
    for c in (1024, 7_000, 4096):
        a = deposit_los_fused(pos, w, sig, res, box, basis, 2, c)
        b = deposit_los_fused_scan(pos, w, sig, res, box, basis, 2, c)
        worst_f = max(worst_f, _rel(a, b))
        ga = jax.grad(lambda p, ww, ss, cc=c: jnp.sum(
            ct * deposit_los_fused(p, ww, ss, res, box, basis, 2, cc)), (0, 1, 2))(pos, w, sig)
        gb = jax.grad(lambda p, ww, ss, cc=c: jnp.sum(
            ct * deposit_los_fused_scan(p, ww, ss, res, box, basis, 2, cc)),
            (0, 1, 2))(pos, w, sig)
        worst_g = max(worst_g, max(_rel(x, y) for x, y in zip(ga, gb)))
    ok = worst_f < 1e-14 and worst_g < 1e-13
    _rec("R8_scan_variant_matches", ok, fwd=worst_f, grad=worst_g,
         n_particles=pos.shape[0])
    assert ok, f"scan variant differs: fwd {worst_f:.2e}, grad {worst_g:.2e}"


def test_r9_conv_is_a_circulant_matmul(setup):
    """The LOS stencil is now ONE GEMM against a circulant, not 41 `jnp.roll`s. Gate BOTH that
    it reproduces the roll form exactly and that its adjoint really is the adjoint -- the
    backward relies on `<conv(a), b> == <a, conv^T(b)>` and nothing else checks it."""
    from hyppm.paint_fused import _conv_axis, _conv_axis_T
    rng = onp.random.default_rng(5)
    res = 32
    mesh = jnp.asarray(rng.normal(size=(res,) * 3))
    other = jnp.asarray(rng.normal(size=(res,) * 3))
    offs = tuple(range(-7, 8))
    taps = onp.asarray(rng.normal(size=len(offs)))

    roll = sum(float(t) * jnp.roll(mesh, int(j), axis=2) for j, t in zip(offs, taps))
    gemm = _conv_axis(mesh, offs, taps, axis=2)
    e_fwd = _rel(roll, gemm)

    lhs = float(jnp.sum(_conv_axis(mesh, offs, taps, axis=2) * other))
    rhs = float(jnp.sum(mesh * _conv_axis_T(other, offs, taps, axis=2)))
    e_adj = abs(lhs - rhs) / abs(lhs)

    # and on a non-final axis, since the implementation moves axes
    roll0 = sum(float(t) * jnp.roll(mesh, int(j), axis=0) for j, t in zip(offs, taps))
    e_ax0 = _rel(roll0, _conv_axis(mesh, offs, taps, axis=0))

    ok = e_fwd < 1e-13 and e_adj < 1e-13 and e_ax0 < 1e-13
    _rec("R9_conv_circulant_matmul", ok, vs_roll=e_fwd, adjoint=e_adj, axis0=e_ax0)
    assert ok, f"circulant conv: fwd {e_fwd:.2e}, adjoint {e_adj:.2e}, axis0 {e_ax0:.2e}"


def test_r10_scan_scatter_matches(setup):
    """`paint_gather.scatter_multi_scan` -- the scan-chunked, hand-differentiated scatter that
    replaces DISCO-DJ's in the force loop -- against the already-gated `scatter_multi_flat`."""
    from hyppm.paint_scatter import scatter_multi_flat
    from hyppm.paint_gather import scatter_multi_scan
    pos, _w, _sig, res, box, _basis, _ct = setup
    n, C = pos.shape[0], 3
    rng = onp.random.default_rng(3)
    w = jnp.asarray(rng.normal(size=(n, C)))
    ctm = jnp.asarray(rng.normal(size=(C, res, res, res)))
    worst_f = worst_p = worst_w = 0.0
    for c in (1024, 7_000, n):
        worst_f = max(worst_f, _rel(scatter_multi_flat(pos, w, res, box),
                                    scatter_multi_scan(pos, w, res, box, c)))
        ga = jax.grad(lambda p, x: jnp.sum(ctm * scatter_multi_flat(p, x, res, box)),
                      (0, 1))(pos, w)
        gb = jax.grad(lambda p, x, cc=c: jnp.sum(ctm * scatter_multi_scan(p, x, res, box, cc)),
                      (0, 1))(pos, w)
        worst_p = max(worst_p, _rel(ga[0], gb[0]))
        worst_w = max(worst_w, _rel(ga[1], gb[1]))
    ok = worst_f < 1e-14 and worst_p < 1e-13 and worst_w < 1e-13
    _rec("R10_scan_scatter_matches", ok, fwd=worst_f, grad_pos=worst_p, grad_weight=worst_w)
    assert ok, f"scan scatter differs: {worst_f:.2e}, {worst_p:.2e}, {worst_w:.2e}"


def test_r11_chan_outer_matches(setup):
    """`chan_outer=True` reorders the deposit's FORWARD to one channel at a time. It is a pure
    memory/time trade (and, measured at RES=512, a losing one -- see sec 19), so what matters is
    that it is exactly equivalent."""
    from hyppm.paint_fused_scan import deposit_los_fused_scan as D
    pos, w, sig, res, box, basis, ct = setup
    a = D(pos, w, sig, res, box, basis, 2, 4096, False)
    b = D(pos, w, sig, res, box, basis, 2, 4096, True)
    e_f = _rel(a, b)
    ga = jax.grad(lambda p, x, s_: jnp.sum(ct * D(p, x, s_, res, box, basis, 2, 4096, False)),
                  (0, 1, 2))(pos, w, sig)
    gb = jax.grad(lambda p, x, s_: jnp.sum(ct * D(p, x, s_, res, box, basis, 2, 4096, True)),
                  (0, 1, 2))(pos, w, sig)
    e = [_rel(x, y) for x, y in zip(ga, gb)]
    ok = e_f < 1e-14 and all(v < 1e-13 for v in e)
    _rec("R11_chan_outer_matches", ok, fwd=e_f, grad_pos=e[0], grad_weight=e[1],
         grad_sigma=e[2])
    assert ok, f"chan_outer differs: {e_f:.2e}, {e}"


def test_r12_operator_dtype_knob(setup):
    """`build_operators_jax(dtype=...)` is purely additive: the DEFAULT must be byte-for-byte
    the historical float64 behaviour, and float32 must agree to float32 precision -- INCLUDING
    the operators derived from `k2` (`O_s2`, `O_lap`), which silently stayed float64 until the
    dtype was threaded through `_fourier_grid_jax` too.
    """
    from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
    rng = onp.random.default_rng(2)
    res, box = 48, 200.0
    dL = jnp.asarray(rng.normal(scale=0.05, size=(res,) * 3))
    lam = onp.pi / (2 * box / res)
    a = build_operators_jax(dL, box, lam)
    b = build_operators_jax(dL.astype(jnp.float32), box, lam, dtype=jnp.float32)
    default_f64 = all(a[n].dtype == jnp.float64 for n in OPERATOR_NAMES)
    all_f32 = all(b[n].dtype == jnp.float32 for n in OPERATOR_NAMES)
    worst = max(_rel(a[n], b[n].astype(jnp.float64)) for n in OPERATOR_NAMES)
    ok = default_f64 and all_f32 and worst < 1e-5
    _rec("R12_operator_dtype_knob", ok, worst_rel=worst, default_is_f64=float(default_f64),
         all_f32=float(all_f32))
    assert ok, (f"dtype knob: default_f64={default_f64}, all_f32={all_f32}, "
                f"worst={worst:.2e}")


def test_zz_write_results():
    OUT.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for v in RESULTS.values() if v["pass"])
    payload = {"suite": "R_paint_fused", "n_gates": len(RESULTS), "n_pass": n_pass,
               "all_pass": n_pass == len(RESULTS), "gates": RESULTS}
    (OUT / "gate_R_paint_fused.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    assert payload["all_pass"], f"{len(RESULTS) - n_pass} gate(s) failed"
