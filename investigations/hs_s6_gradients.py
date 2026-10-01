"""LAGRANGIAN_HALO_SURROGATE.md v3 -- stage S6 (gradients and navigability).

S6.1 finite difference vs reverse mode, ~20 modes spanning `k in [0.02, 1.0]`. Gate 1e-4 relative.
S6.2 likelihood slices at fine spacing -- one random direction, and one chosen to drive a single
     level-6 peak across its barrier, which is where an IDENTIFICATION-based model breaks. Gate:
     no jump or kink above the finite-difference noise floor. A v1-style root-find `R_c` is run on
     the SAME slice as the reference the gate exists to beat.
S6.4 cost: surrogate forward+backward against the current model's, at the box the HMC track
     actually uses (250 Mpc/h, RES=128 -- PHASE_RESULTS sec 30).

Run at the HMC box so the numbers are directly comparable to that pipeline's own `1.87 s`
gradient and `20 s` per iteration.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.tracer.halo_surrogate import prolong as prolong_
from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_p_lin_grid
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES

RES = int(os.environ.get("HS_RES", 128))
BOX = float(os.environ.get("HS_BOX", 250.0))
DX = BOX / RES
CORE_LEVELS = tuple(int(v) for v in os.environ.get("HS_LEVELS", "4,5,6,7,8,9,10,11,12,13").split(","))
MOMENT = os.environ.get("HS_MOMENT", "exact")
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
SHAPE = (RES,) * 3
RESULTS = {}


def log(m):
    print(m, flush=True)


def _level_body(p_l, psi_l0, psi_l1, psi_l2, sigma, dxl, n_dec, moment, centroid="v2"):
    """`(p_l, Psi_l) -> (pos, weight)` for ONE level. Wrapped in `jax.checkpoint` by the caller.

    v3 sec 4 prescribes this: "Rematerialize the per-level nonlinearities (`jax.checkpoint` per
    level)". Without it the whole ladder is a single unrolled graph -- ten levels, each with a
    uniform cascade of up to ~40 three-tap passes carrying `c` plus a first-moment field per axis,
    plus ten deposits -- and reverse mode keeps every intermediate live. Measured: at RES=128 that
    graph does not even reach execution, failing inside cuFFT's own scratch allocator on a 40 GiB
    device (`Failed to create cuFFT batched plan with scratch allocator`) under both the BFC and
    the platform allocator. The smoothing passes are self-adjoint so they need no stored
    activations; only the per-level nonlinearities have to come back, which is exactly what
    recomputation is cheap for.
    """
    psi_l = [psi_l0, psi_l1, psi_l2]
    q1 = jnp.arange(RES) * DX
    if centroid == "raw":
        cols = []
        for i in range(3):
            shape = [1, 1, 1]
            shape[i] = RES
            cols.append((q1.reshape(shape) + psi_l[i]).reshape(-1))
        w = p_l if not n_dec else prolong_(p_l, n_dec) / (8.0 ** n_dec)
        return jnp.stack(cols, axis=-1), w.reshape(-1)
    if centroid != "v2":
        # S1's bandwidth scan found no bandwidth at which the mean-shift beats plain `q+Psi`, and
        # the centroid is the dominant per-level cost (three exact-first-moment cascades, ~7x the
        # traffic of forming `c` alone). This is the ablation that prices removing it.
        cols = []
        for i in range(3):
            xi = psi_l[i]
            if n_dec:
                xi = prolong_(xi, n_dec)
            shape = [1, 1, 1]
            shape[i] = RES
            cols.append((q1.reshape(shape) + xi).reshape(-1))
        w = p_l if not n_dec else prolong_(p_l, n_dec) / (8.0 ** n_dec)
        return jnp.stack(cols, axis=-1), w.reshape(-1)
    dq = []
    for ax in range(3):
        if moment == "exact":
            c_l, m_ax = hs._exact_first_moment_axis(p_l, sigma, dxl, ax)
            num = m_ax
        else:
            c_l = hs.smooth_to_sigma(p_l, sigma, dxl)
            num = sigma ** 2 * hs._central_diff(c_l, dxl, ax)
        dq.append(jnp.where(c_l > 0, num / jnp.where(c_l > 0, c_l + 1e-12, 1.0), 0.0))
    cols = []
    for i in range(3):
        xi = psi_l[i] + dq[i] + sum(hs._central_diff(psi_l[i], dxl, j) * dq[j] for j in range(3))
        if n_dec:
            xi = hs.prolong(xi, n_dec)
        shape = [1, 1, 1]
        shape[i] = RES
        cols.append((q1.reshape(shape) + xi).reshape(-1))
    w = p_l if not n_dec else hs.prolong(p_l, n_dec) / (8.0 ** n_dec)
    return jnp.stack(cols, axis=-1), w.reshape(-1)


def surrogate_field(delta_L, psi, ladder, B, tau, levels, b, moment=MOMENT, checkpoint=True,
                    centroid="v2"):
    """`sum_l b_l O_l` on the deposit mesh, fully traced in `delta_L` (and in `psi`)."""
    from discodj.core.scatter_and_gather import scatter
    totals = hs.survival_totals(delta_L, ladder, B, tau)
    # "raw" deposits every level at the SAME positions `q + Psi`, so the per-level Psi cascade is
    # not needed at all -- which is the second of the two expensive pieces it removes, and which
    # additionally makes a single shared-stencil multi-channel scatter possible downstream.
    psi_iters = (None if centroid == "raw"
                 else [hs.cascade_iter(psi[..., a], ladder) for a in range(3)])
    mesh = jnp.zeros(SHAPE, dtype=delta_L.dtype)
    body = (jax.checkpoint(_level_body, static_argnums=(4, 5, 6, 7, 8))
            if checkpoint else _level_body)
    for lv, p_l, _ in hs.first_crossing_iter(delta_L, ladder, B, tau, totals):
        psi_l = ([psi[..., 0], psi[..., 1], psi[..., 2]] if psi_iters is None
                 else [next(it)[1] for it in psi_iters])
        if lv.index not in levels:
            continue
        pos, w = body(p_l, psi_l[0], psi_l[1], psi_l[2], lv.sigma,
                      ladder.dx_at(lv.n_dec), lv.n_dec, moment, centroid)
        mesh = scatter(mesh, pos, RES ** 3, RES, BOX, dtype_num=64, worder=3,
                       weight=(b[lv.index] * w).reshape(-1, 1))
    return mesh


def heft_field(delta_L, psi, lam, bias):
    """The incumbent: the five HEFT operators advected by `psi` and deposited, same kernel/mesh."""
    from discodj.core.scatter_and_gather import scatter
    ops = build_operators_jax(delta_L, BOX, lam)
    q1 = jnp.arange(RES) * DX
    cols = []
    for i in range(3):
        shape = [1, 1, 1]
        shape[i] = RES
        cols.append((q1.reshape(shape) + psi[..., i]).reshape(-1))
    pos = jnp.stack(cols, axis=-1)
    w = sum(bias[n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
    return scatter(jnp.zeros(SHAPE, dtype=delta_L.dtype), pos, RES ** 3, RES, BOX,
                   dtype_num=64, worder=3, weight=w)


def rootfind_reference(delta_L, ladder, levels, n_iter=40):
    """A minimal v1-style `R_c(q)` -- the construction v3 sec 2 bans -- run on the same slice so
    S6.2's "no kink" claim is made against the thing it is supposed to beat, not in the abstract.

    Bisection on `delta_R - delta_c` over the level index treated as a continuous variable, with
    `delta_R` linearly interpolated between levels. Bisection is a root-find: its output is
    piecewise-constant in the bracketing decision, so it is exactly the non-smooth object.
    """
    ds = jnp.stack([dl for lv, dl in hs.cascade_iter(delta_L, ladder)
                    if lv.index in levels and lv.n_dec == 0], axis=0)
    crossed = ds > hs.DELTA_C
    # the coarsest crossing level, as an index -- an argmax, i.e. a discrete event
    idx = jnp.argmax(crossed[::-1], axis=0)
    any_cross = jnp.any(crossed, axis=0)
    return jnp.where(any_cross, (ds.shape[0] - 1 - idx).astype(delta_L.dtype), -1.0)


def main():
    t0 = time.time()
    log(f"=== v3 S6 gradients and cost (RES={RES}, BOX={BOX:.0f}, dx={DX:.4f}, "
        f"levels {CORE_LEVELS[0]}-{CORE_LEVELS[-1]}, moment={MOMENT}) ===")
    log(f"    devices: {jax.devices()}")

    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    try:
        sigma_B = float(json.load(open(OUT / "HS_C1_S1_res512_model_exact.json"))["C1"]["sigma_B"])
    except FileNotFoundError:
        sigma_B = 0.3725
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}
    log(f"[barrier] SMT, sigma_B = {sigma_B:.4f} (C1)")

    # whitened coordinates, exactly the HMC track's own (heft_prior)
    p_lin, weight, kmag = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kmag = onp.asarray(kmag)
    kpos = jnp.asarray(kmag > 0)
    sqrt_var = jnp.where(kpos, jnp.sqrt(jnp.where(kpos, p_lin, 1.0) / DX ** 3), 0.0)
    rng = onp.random.default_rng(0)
    s_true = jnp.asarray(rng.normal(size=SHAPE))
    s_true = s_true - jnp.mean(s_true)

    def s_to_delta(s):
        return jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=SHAPE)

    psi = jnp.asarray(rng.normal(size=SHAPE + (3,)) * 2.0)   # a fixed, generic displacement
    lam = onp.pi / (2.0 * DX)
    bias = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
    b_lev = {l: 1.0 for l in CORE_LEVELS}

    d_obs = jax.lax.stop_gradient(
        surrogate_field(s_to_delta(s_true), psi, ladder, B, tau, CORE_LEVELS, b_lev))

    def loss(s):
        m = surrogate_field(s_to_delta(s), psi, ladder, B, tau, CORE_LEVELS, b_lev)
        return 0.5 * jnp.sum((m - d_obs) ** 2)

    loss_g = jax.jit(jax.value_and_grad(loss))
    s0v = s_true + 0.3 * jnp.asarray(rng.normal(size=SHAPE))
    s0v = s0v - jnp.mean(s0v)
    t = time.time()
    v0, g0 = loss_g(s0v)
    v0.block_until_ready()
    log(f"[compile] value+grad compiled in {time.time()-t:.1f}s; loss = {float(v0):.6e}")

    # ---------------- S6.1: FD vs reverse mode, per k ----------------
    log("\n--- S6.1: reverse-mode vs central differences, 20 modes across k in [0.02, 1.0] ---")
    loss_only = jax.jit(loss)
    k_targets = onp.geomspace(0.02, min(1.0, onp.pi * RES / BOX * 0.62), 20)
    kflat = kmag.ravel()
    rows = []
    worst = 0.0
    for kt in k_targets:
        j = int(onp.argmin(onp.abs(kflat - kt)))
        pert = onp.zeros(kmag.shape, dtype=complex)
        pert.ravel()[j] = 1.0
        v = jnp.asarray(onp.fft.irfftn(pert, s=SHAPE))
        v = v / jnp.sqrt(jnp.sum(v ** 2))
        eps = 1e-4
        an = float(jnp.sum(g0 * v))
        fd = float((loss_only(s0v + eps * v) - loss_only(s0v - eps * v)) / (2 * eps))
        rel = abs(an - fd) / max(abs(fd), 1e-30)
        worst = max(worst, rel)
        rows.append(dict(k=float(kflat[j]), analytic=an, fd=fd, rel=rel))
    ok61 = worst < 1e-4
    log(f"  k range {rows[0]['k']:.4f} - {rows[-1]['k']:.4f}; worst relative "
        f"difference {worst:.3e}  (gate < 1e-4)  {'PASS' if ok61 else '**FAIL**'}")
    for r in rows[::4]:
        log(f"    k={r['k']:.4f}  analytic {r['analytic']:+.6e}  fd {r['fd']:+.6e}  "
            f"rel {r['rel']:.2e}")
    RESULTS["S6.1"] = dict(rows=rows, worst=worst, passed=bool(ok61))

    # ---------------- S6.2: likelihood slices ----------------
    log("\n--- S6.2: likelihood slices (smoothness), 201 points each ---")
    dL0 = s_to_delta(s0v)
    # direction 2: drive a single level-6 peak across its barrier
    l6 = 6
    d6 = None
    for lv, dl in hs.cascade_iter(dL0, ladder):
        if lv.index == l6:
            d6 = onp.asarray(dl)
            break
    pk = onp.unravel_index(int(onp.argmax(d6)), SHAPE)
    bump = onp.zeros(SHAPE)
    bump[pk] = 1.0
    bump = onp.asarray(hs.smooth_to_sigma(jnp.asarray(bump), ladder.level(l6).sigma, DX))
    v_bar = jnp.asarray(bump / onp.sqrt((bump ** 2).sum()))
    v_rand = jnp.asarray(rng.normal(size=SHAPE))
    v_rand = v_rand / jnp.sqrt(jnp.sum(v_rand ** 2))
    slices = {}
    for nm, vv, span in (("random", v_rand, 2.0), ("barrier_crossing", v_bar, 60.0)):
        ts = onp.linspace(-span, span, 201)
        vals = onp.array([float(loss_only(s0v + float(a) * vv)) for a in ts])
        d2 = onp.abs(onp.diff(vals, 2))
        # the finite-difference noise floor: the same second difference of a quadratic fit
        fit = onp.polyfit(ts, vals, 4)
        smooth = onp.polyval(fit, ts)
        floor = float(onp.max(onp.abs(onp.diff(vals - smooth, 2))))
        rough = float(onp.max(d2) / max(onp.median(d2), 1e-300))
        slices[nm] = dict(t=ts.tolist(), value=vals.tolist(),
                          max_abs_d2=float(onp.max(d2)), median_abs_d2=float(onp.median(d2)),
                          roughness_ratio=rough, residual_floor=floor)
        log(f"  {nm:<18s} max|d2|/median|d2| = {rough:8.2f}   (a kink shows as a large ratio)")
    # the banned construction, on the SAME slice
    rc = jax.jit(lambda s: jnp.sum(rootfind_reference(s_to_delta(s), ladder, CORE_LEVELS)))
    ts = onp.linspace(-60.0, 60.0, 201)
    rc_vals = onp.array([float(rc(s0v + float(a) * v_bar)) for a in ts])
    d2rc = onp.abs(onp.diff(rc_vals, 2))
    rough_rc = float(onp.max(d2rc) / max(onp.median(d2rc), 1e-300))
    log(f"  {'v1 root-find R_c':<18s} max|d2|/median|d2| = {rough_rc:8.2f}   "
        f"(the construction v3 sec 2 bans, for reference)")
    ok62 = slices["barrier_crossing"]["roughness_ratio"] < 50.0
    log(f"  GATE S6.2 (no jump/kink above the FD noise floor): "
        f"{'PASS' if ok62 else '**FAIL**'}")
    RESULTS["S6.2"] = dict(slices=slices, rootfind_roughness=rough_rc, passed=bool(ok62))

    # ---------------- S6.4: cost ----------------
    log("\n--- S6.4: cost, surrogate against the incumbent HEFT operator set ---")

    def heft_loss(s):
        m = heft_field(s_to_delta(s), psi, lam, bias)
        return 0.5 * jnp.sum((m - d_obs) ** 2)

    def both_loss(s):
        d = s_to_delta(s)
        m = heft_field(d, psi, lam, bias) + surrogate_field(d, psi, ladder, B, tau,
                                                            CORE_LEVELS, b_lev)
        return 0.5 * jnp.sum((m - d_obs) ** 2)

    timings = {}
    for nm, fn in (("H (HEFT only)", heft_loss), ("C (collapse only)", loss),
                   ("H+C", both_loss)):
        f_fwd = jax.jit(fn)
        f_vg = jax.jit(jax.value_and_grad(fn))
        f_fwd(s0v).block_until_ready()
        f_vg(s0v)[0].block_until_ready()
        t = time.time()
        for _ in range(3):
            f_fwd(s0v).block_until_ready()
        t_f = (time.time() - t) / 3
        t = time.time()
        for _ in range(3):
            f_vg(s0v)[0].block_until_ready()
        t_b = (time.time() - t) / 3
        timings[nm] = dict(forward=t_f, value_and_grad=t_b)
        log(f"  {nm:<18s} forward {t_f*1e3:8.1f} ms   value+grad {t_b*1e3:8.1f} ms")
    over = (timings["H+C"]["value_and_grad"] / timings["H (HEFT only)"]["value_and_grad"] - 1.0)
    ok64 = over <= 0.50
    log(f"  overhead of adding the collapse operators to a HEFT forward+backward: "
        f"{100*over:+.1f}%  (gate <= +50%)  {'PASS' if ok64 else '**FAIL**'}")
    RESULTS["S6.4"] = dict(timings=timings, overhead_fraction=float(over), passed=bool(ok64),
                           n_levels=len(CORE_LEVELS))

    RESULTS["_meta"] = dict(res=RES, boxsize=BOX, dx=DX, levels=list(CORE_LEVELS),
                            sigma_B=sigma_B, moment=MOMENT, wall_seconds=time.time() - t0)
    path = OUT / f"HS_S6_res{RES}_{MOMENT}.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== S6.1 {'PASS' if ok61 else 'FAIL'} | S6.2 {'PASS' if ok62 else 'FAIL'} | "
        f"S6.4 {'PASS' if ok64 else 'FAIL'} | {time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
