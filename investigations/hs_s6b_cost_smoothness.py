"""LAGRANGIAN_HALO_SURROGATE.md v3 -- S6.2 and S6.4, rebuilt after the first attempt scored both
against the wrong reference.

S6.4. v3 sec 4's gate is "surrogate forward+backward adds <= 50% to the wall-clock of the CURRENT
forward+backward MODEL". The first run compared against the HEFT operator deposit alone (17.7 ms
at RES=128), which is not the current model -- the current model is the BullFrog dynamics plus
the operators plus the RSD deposit, and PHASE_RESULTS sec 30 measures its gradient at 1.87 s at
exactly this configuration. Against the operator deposit the surrogate reads +1480%; against the
actual model it is a completely different number. This run measures the real thing rather than
quoting it, by importing `heft_hmc_phases.make_forward` itself -- the production forward, not a
re-implementation of it.

S6.2. The first metric, `max|d2|/median|d2|` along a slice, measures curvature VARIATION, not a
kink: over the +-60 span the loss changes by orders of magnitude, so a large ratio is expected
from a perfectly smooth function (and the "random" direction, where the loss is near-quadratic,
duly read 1.00). Worse, the v1 root-find reference was SUMMED over 128^3 cells, which averages its
own discontinuities away and made the banned construction look smoother (5.40) than the smooth
one (1342) -- an obviously wrong comparison, and the tell that the metric was measuring the wrong
thing.

The rebuilt test is the decisive one: compare the ANALYTIC directional derivative
`dL/dt = <grad L(s + t v), v>` against the numerical derivative of the sampled curve, at every
point along the slice. A kink is a jump in `dL/dt`, so it shows as a LOCALISED mismatch; a smooth
function with strong curvature variation shows none. The same statistic is computed for a single
cell's root-find `R_c` (not a box sum), which is where its discontinuity actually lives.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("HH_RES", os.environ.get("HS_RES", "128"))
os.environ.setdefault("HH_BOX", os.environ.get("HS_BOX", "250.0"))
os.environ.setdefault("SMOOTH_RES", os.environ["HH_RES"])
os.environ.setdefault("SMOOTH_BOXSIZE", os.environ["HH_BOX"])

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_p_lin_grid
from hs_s6_gradients import surrogate_field, rootfind_reference

RES = int(os.environ["HH_RES"])
BOX = float(os.environ["HH_BOX"])
DX = BOX / RES
SHAPE = (RES,) * 3
CORE_LEVELS = tuple(range(4, 14))
MOMENT = os.environ.get("HS_MOMENT", "exact")
OUT = Path(__file__).resolve().parent.parent / "results"
RESULTS = {}


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== v3 S6.2 + S6.4, rebuilt (RES={RES}, BOX={BOX:.0f}) ===")
    log(f"    devices: {jax.devices()}")

    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    sigma_B = float(json.load(open(OUT / "HS_C1_S1_res512_model_exact.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}
    b_lev = {l: 1.0 for l in CORE_LEVELS}

    p_lin, weight, kmag = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kpos = jnp.asarray(onp.asarray(kmag) > 0)
    sqrt_var = jnp.where(kpos, jnp.sqrt(jnp.where(kpos, p_lin, 1.0) / DX ** 3), 0.0)

    def s_to_delta(s):
        return jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=SHAPE)

    rng = onp.random.default_rng(0)
    s_true = jnp.asarray(rng.normal(size=SHAPE))
    s_true = s_true - jnp.mean(s_true)
    psi = jnp.asarray(rng.normal(size=SHAPE + (3,)) * 2.0)
    s0v = s_true + 0.3 * jnp.asarray(rng.normal(size=SHAPE))
    s0v = s0v - jnp.mean(s0v)

    # =========================================================================================
    # S6.4 -- against the ACTUAL production forward model
    # =========================================================================================
    log("\n--- S6.4: cost against the REAL forward model (dynamics + HEFT + RSD deposit) ---")
    import heft_hmc_phases as hhp
    cosmo = hc.build_cosmo()
    fwd, finfo = hhp.make_forward(cosmo)
    log(f"    production forward: N_s={finfo['n_steps']}, total substeps={finfo['total_substeps']}, "
        f"deposit={finfo['deposit']}")

    d_hat0 = jnp.fft.rfftn(s_to_delta(s0v))
    tgt = jax.lax.stop_gradient(fwd(d_hat0))

    def model_loss(s):
        return 0.5 * jnp.sum((fwd(jnp.fft.rfftn(s_to_delta(s))) - tgt) ** 2)

    def surr_loss(s):
        m = surrogate_field(s_to_delta(s), psi, ladder, B, tau, CORE_LEVELS, b_lev, moment=MOMENT)
        return 0.5 * jnp.sum(m ** 2)

    def surr_loss_raw(s):
        m = surrogate_field(s_to_delta(s), psi, ladder, B, tau, CORE_LEVELS, b_lev, moment=MOMENT,
                            centroid="raw")
        return 0.5 * jnp.sum(m ** 2)

    def both_loss_raw(s):
        return model_loss(s) + surr_loss_raw(s)

    def surr_loss_nc(s):
        m = surrogate_field(s_to_delta(s), psi, ladder, B, tau, CORE_LEVELS, b_lev, moment=MOMENT,
                            centroid="v1")
        return 0.5 * jnp.sum(m ** 2)

    def both_loss(s):
        return model_loss(s) + surr_loss(s)

    def both_loss_nc(s):
        return model_loss(s) + surr_loss_nc(s)

    timings = {}
    for nm, fn in (("production model", model_loss), ("surrogate alone", surr_loss),
                   ("surrogate, NO centroid", surr_loss_nc),
                   ("model + surrogate", both_loss),
                   ("model + surr, NO centroid", both_loss_nc),
                   ("surrogate, RAW", surr_loss_raw),
                   ("model + surr, RAW", both_loss_raw)):
        t = time.time()
        f_vg = jax.jit(jax.value_and_grad(fn))
        f_vg(s0v)[0].block_until_ready()
        t_c = time.time() - t
        t = time.time()
        for _ in range(3):
            f_vg(s0v)[0].block_until_ready()
        t_b = (time.time() - t) / 3
        timings[nm] = dict(value_and_grad=t_b, compile=t_c)
        log(f"  {nm:<20s} value+grad {t_b*1e3:9.1f} ms   (compile {t_c:6.1f} s)")
    base = timings["production model"]["value_and_grad"]
    over = timings["model + surrogate"]["value_and_grad"] / base - 1.0
    over_nc = timings["model + surr, NO centroid"]["value_and_grad"] / base - 1.0
    ok64 = over <= 0.50
    log(f"  overhead of the surrogate on the REAL model's forward+backward: {100*over:+.1f}%  "
        f"(gate <= +50%)  {'PASS' if ok64 else '**FAIL**'}")
    over_raw = timings["model + surr, RAW"]["value_and_grad"] / base - 1.0
    log(f"  the same with RAW positions (no centroid, no Psi cascade):     {100*over_raw:+.1f}%"
        f"   ({timings['surrogate alone']['value_and_grad']/timings['surrogate, RAW']['value_and_grad']:.2f}x "
        f"cheaper for the surrogate itself)")
    log(f"  the same WITHOUT the mean-shift centroid:                      {100*over_nc:+.1f}%"
        f"   ({timings['surrogate alone']['value_and_grad']/timings['surrogate, NO centroid']['value_and_grad']:.2f}x "
        f"cheaper for the surrogate itself)")
    RESULTS["S6.4"] = dict(timings=timings, overhead_fraction=float(over),
                           overhead_fraction_no_centroid=float(over_nc),
                           overhead_fraction_raw=float(over_raw), passed=bool(ok64),
                           n_levels=len(CORE_LEVELS), baseline="production forward model "
                           "(hyppm.bullfrog dynamics + HEFT operators + RSD LOS deposit)")

    # =========================================================================================
    # S6.2 -- smoothness, measured as a jump in the DIRECTIONAL DERIVATIVE
    # =========================================================================================
    log("\n--- S6.2 (rebuilt): analytic dL/dt against the slice's own numerical derivative ---")
    loss_only = jax.jit(surr_loss)
    grad_only = jax.jit(jax.grad(surr_loss))

    dL0 = s_to_delta(s0v)
    d6 = None
    for lv, dl in hs.cascade_iter(dL0, ladder):
        if lv.index == 6:
            d6 = onp.asarray(dl)
            break
    pk = onp.unravel_index(int(onp.argmax(d6)), SHAPE)
    bump = onp.zeros(SHAPE)
    bump[pk] = 1.0
    bump = onp.asarray(hs.smooth_to_sigma(jnp.asarray(bump), ladder.level(6).sigma, DX))
    v_bar = jnp.asarray(bump / onp.sqrt((bump ** 2).sum()))
    v_rand = jnp.asarray(rng.normal(size=SHAPE))
    v_rand = v_rand / jnp.sqrt(jnp.sum(v_rand ** 2))

    out62 = {}
    for nm, vv, span, n in (("random", v_rand, 2.0, 81),
                            ("barrier_crossing", v_bar, 60.0, 161)):
        ts = onp.linspace(-span, span, n)
        vals = onp.array([float(loss_only(s0v + float(a) * vv)) for a in ts])
        ana = onp.array([float(jnp.sum(grad_only(s0v + float(a) * vv) * vv)) for a in ts])
        num = onp.gradient(vals, ts)
        scale = max(onp.max(onp.abs(ana)), 1e-300)
        # central-difference truncation error on a smooth curve is O(h^2 L''') -- estimate it
        # from the curve itself so the comparison is against the right floor
        h = ts[1] - ts[0]
        trunc = (h ** 2 / 6.0) * onp.max(onp.abs(onp.gradient(onp.gradient(ana, ts), ts)))
        mism = onp.abs(ana - num)
        worst = float(onp.max(mism[2:-2]) / scale)
        floor = float(trunc / scale)
        out62[nm] = dict(worst_rel_mismatch=worst, truncation_floor_rel=floor,
                         ratio=worst / max(floor, 1e-300))
        log(f"  {nm:<18s} worst |analytic - numerical| dL/dt = {worst:.3e} of max|dL/dt|; "
            f"FD truncation floor {floor:.3e}  -> ratio {worst/max(floor,1e-300):8.2f}")

    # the banned construction, at a SINGLE cell (where its discontinuity actually lives)
    rc_cell = jax.jit(lambda s: rootfind_reference(s_to_delta(s), ladder, CORE_LEVELS)[pk])
    ts = onp.linspace(-60.0, 60.0, 161)
    rc_vals = onp.array([float(rc_cell(s0v + float(a) * v_bar)) for a in ts])
    n_jump = int((onp.abs(onp.diff(rc_vals)) > 0.5).sum())
    log(f"  v1 root-find R_c at the SAME single cell: {n_jump} discontinuous level changes along "
        f"the slice (values {rc_vals.min():.0f} to {rc_vals.max():.0f}) -- this is the object v3 "
        f"sec 2 bans, and it is a step function where the surrogate is C^inf")
    ok62 = out62["barrier_crossing"]["ratio"] < 10.0 and out62["random"]["ratio"] < 10.0
    log(f"  GATE S6.2 (no derivative jump above the FD truncation floor): "
        f"{'PASS' if ok62 else '**FAIL**'}")
    RESULTS["S6.2"] = dict(slices=out62, rootfind_n_jumps=n_jump, passed=bool(ok62),
                           note="scored as a jump in dL/dt against the FD truncation floor; the "
                                "first attempt used max|d2|/median|d2|, which measures curvature "
                                "variation, and summed the root-find reference over 128^3 cells, "
                                "which averaged its own discontinuities away")

    RESULTS["_meta"] = dict(res=RES, boxsize=BOX, dx=DX, levels=list(CORE_LEVELS),
                            sigma_B=sigma_B, moment=MOMENT, wall_seconds=time.time() - t0)
    path = OUT / f"HS_S6B_res{RES}_{MOMENT}.json"
    with open(path, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    log(f"\n=== S6.2 {'PASS' if ok62 else 'FAIL'} | S6.4 {'PASS' if ok64 else 'FAIL'} | "
        f"{time.time()-t0:.1f}s | wrote {path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
