"""The CONTINUOUS `N_s` anneal on the open-boundary chunked forward.

THE DISTINCTION THAT MATTERS, because I built the wrong one first. There are two things in this
project called an anneal:

  * DISCRETE RUNGS -- jump `N_P` 1 -> 2 -> 4 -> 8, each jump a discontinuous change of the model
    the optimizer is descending. `chunk_infer_anneal.py` / `chunk_infer_openbc_anneal.py`.
    LADDER_RESULTS.md sec 4 measured the cost of exactly this: a discontinuous model change
    re-settles the optimizer into a worse basin.
  * CONTINUOUS HOMOTOPY (LADDER_RESULTS.md sec 7, `smooth_step_schedule.py`) -- **append a short
    step at the end of the schedule and let it grow while the others shrink until all are equal,
    then repeat.** One scalar `s` in `[1, N_max]`, `N = floor(s)`, `t = s - N`:

        interval i < N :  (1 - t/(N+1)) / N     (the existing steps, shrinking)
        interval N     :  t/(N+1)               (the new step, growing from zero)

    `t=0` is `N` equal steps plus a zero-length one; `t=1` is `N+1` equal steps, which is the
    `t=0` state of the next `N`. Continuous in `s` by construction, bit-identical to
    `driver.bullfrog_schedule` at integer `s` (`0.00e+00`, verified in sec 7), and the total
    field-substep budget is invariant along the whole path.

THIS FILE IS THE SECOND ONE. `k_max` is slaved to the same continuous `s` -- `k_max(s) =
k_final * s / N_max` -- so the band the likelihood sees moves continuously with the model, rather
than stepping whenever the model steps.

`s` IS QUANTIZED, and that is a compile-time limit rather than a physical one: `run_chunk` bakes
the per-step substep counts into its trace, so each distinct `s` costs one XLA compile of eight
per-chunk forwards and eight gradients. `CS_STOPS` (default 12) sets how many distinct `s` values
the ramp visits. `s` ramps over the first `CS_RAMP` (0.6) of the iteration budget and is then HELD
at `N_max`, so the true model still gets a real budget -- sec 7's own fix for the starved-final-
rung failure of sec 4.

The CG state (direction and gradient) is CARRIED across an `s` change, never reset: a continuation
method's premise is that the objective barely moves between stops. Every step is still line-search
checked against the current objective, so a stale direction can cost a halving but cannot produce
an uphill move.

    CO_RES=256 CO_BUF=32 CS_NMAX=8 CS_ITERS=60 python3 chunk_infer_openbc_smooth.py
"""
import gc
import json
import math
import os
import time

import numpy as onp
import jax
import jax.numpy as jnp

import chunk_infer_openbc as CO
from hyppm.inference import smooth_step_schedule as SS
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
from hyppm import bullfrog, chunked, calibration as cal
from hyppm.paint_gather import scatter_multi_scan
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

BOX, RES_G, NC, NL, BUF, DX = CO.BOX, CO.RES_G, CO.NC, CO.NL, CO.BUF, CO.DX
BOX_L, RES_GH, DX_GH = CO.BOX_L, CO.RES_GH, CO.DX_GH
A_INI, CS_SPEED, SHELL, WS0 = CO.A_INI, CO.CS, CO.SHELL, CO.WS0
CHUNK_LOCAL = CO.CHUNK_LOCAL

# EVERY DEFAULT BELOW MATCHES `heft_smooth_ns_movie.py`, the single-chunk implementation of this
# same homotopy, rather than being re-chosen here. Values that differed in the first version of
# this file are called out where they appear.
N_MAX = int(os.environ.get("CS_NMAX", 8))
N_ITERS = int(os.environ.get("CS_ITERS", 60))
N_STOPS = int(os.environ.get("CS_STOPS", 25))       # reference default (was 12: too coarse)
RAMP = float(os.environ.get("CS_RAMP", 0.60))       # reference `RAMP_FRAC`
S_START = float(os.environ.get("CS_SSTART", 2.0))   # reference starts at 1; see `s_schedule`
N_BAND_STOPS = int(os.environ.get("CS_BANDSTOPS", 24))   # reference `N_BAND_STOPS`
# the CALIBRATED cap: `k_max(s) = K_CAL * s / N_max` tracks the measured `T ~ 0.99` boundary
# (`0.05, 0.10, 0.20, 0.40` at `s = 1, 2, 4, 8`; LADDER_RESULTS.md sec 8)
K_CAL = float(os.environ.get("CS_KCAL", CO.K_MAX))
# where the band ends up AFTER `s` reaches `N_max`. Once `s = N_max` the model is exact
# (`T = 1` by construction) so the `k_Nyq/4` cap -- which came from the transfer calibration --
# no longer binds, and the reference's `tslavedfull` mode keeps opening the band. THIS is what
# reaches the non-linear phase information; it does NOT require a finer mesh, which an earlier
# analysis in this session wrongly concluded.
K_TARGET = float(os.environ.get("CS_KTARGET", 0.6))
TAPER_W = float(os.environ.get("CS_TAPERW", 6.0))   # FACTOR in k, log-centred -- reference value.
# (was a linear 15% taper here: not the same shape, and the record measures a hard/narrow taper
# as strictly worse -- `width=6.0` is the amendment that fixed the ringing.)
SIGMA_IC = float(os.environ.get("CS_SIGMA_IC", 0))
# 3D snapshot cadence. The 3x2 galaxy animation needs the FULL delta_L at each frame, not a 2D
# slice: columns 2 and 3 are a z=0 density and an RSD galaxy catalogue, and both require running
# the forward model, which a slice cannot feed. 67 MB/frame as float32 at RES=256; every 2nd
# iteration keeps a 60-iteration run near 2 GB.
SNAP_EVERY = int(os.environ.get("CS_SNAP_EVERY", 2))
SMOOTH = bool(int(os.environ.get("CS_SMOOTH", "1")))  # 0 = flat control at s = N_MAX throughout
K_ONLY = bool(int(os.environ.get("CS_KONLY", "0")))
TAG = os.environ.get("CS_TAG", "obc_smooth" if SMOOTH else "obc_flat")
OUT = CO.OUT
FRAMES = OUT / f"chunk_infer_{TAG}_frames"
FRAMES.mkdir(parents=True, exist_ok=True)


def sched_of_iter(it):
    """`(s, k_max)` at iteration `it` -- the reference's `tslavedfull`, transcribed.

    Phase 1 (`it/total <= RAMP`): ramp `s` from `S_START` to `N_MAX`, quantized to `N_STOPS`
    levels, with `k_max` SLAVED to it at the calibrated `K_CAL * s / N_MAX`.
    Phase 2: hold `s = N_MAX` and keep OPENING the band, `K_CAL -> K_TARGET` over
    `N_BAND_STOPS` steps. Opening the band costs NO compile -- the filter is applied to the
    assembled residual outside `run_chunk`, so it is data, not a trace constant. Only phase 1
    compiles.

    `S_START = 2` rather than the reference's `1`: at `s = 1` the single step carries the whole
    elapsed time and so needs the entire CFL substep budget (`4307`) in one `lax.scan`, which is
    both the slowest iteration and the heaviest compile of the run, for the least informative
    model. Dropping it is explicitly sanctioned and costs only the very start of the homotopy.
    """
    if not SMOOTH:
        return float(N_MAX), K_TARGET
    u = it / max(N_ITERS - 1.0, 1.0)
    if u <= RAMP:
        v = min(it / max(RAMP * N_ITERS, 1.0), 1.0)
        raw = S_START + (N_MAX - S_START) * v
        q = round((raw - S_START) / (N_MAX - S_START) * (N_STOPS - 1)) / (N_STOPS - 1)
        s_ = S_START + (N_MAX - S_START) * float(q)
        return s_, K_CAL * (s_ / N_MAX)
    v = (u - RAMP) / (1.0 - RAMP)
    j = int(round(v * (N_BAND_STOPS - 1)))
    return float(N_MAX), K_CAL + (K_TARGET - K_CAL) * (j / (N_BAND_STOPS - 1.0))


_sched_of_iter_full = sched_of_iter


def sched_of_iter(it):                                          # noqa: F811
    """`CS_KONLY=1`: anneal the BAND ONLY, holding `s = N_MAX` for the whole run.

    The third arm of the comparison, and the one that isolates the question. `sm_anneal` moves
    `s` and `k_max` TOGETHER, so a difference against `sm_flat` cannot be attributed to either.
    This arm keeps the `k_max` path BIT-IDENTICAL to `sm_anneal`'s and holds `s` fixed, so
    `k_only` vs `anneal` differs ONLY in the step-count ramp and `k_only` vs `flat` differs ONLY
    in the band schedule. Three arms, two controlled contrasts.

    Its cost profile is different in kind, not just degree:
      * ONE distinct `s`, so 2 XLA compiles for the whole run instead of 50. Opening the band is
        free by construction -- the filter is applied to the assembled residual OUTSIDE
        `run_chunk`, so it is data, not a trace constant.
      * the FULL substep budget (4307) at every iteration, because `cs_of_s(N_MAX) = CS_SPEED`.
        There is no `8/s` saving here and there cannot be: the saving is bought with `s`, and
        this arm does not spend `s`.
      * the CG restart of 24.1 still fires at each band stop, because the objective genuinely
        changes when `k_max` does. That is a correctness cost, not an artifact.
    """
    s_, k_ = _sched_of_iter_full(it)
    return (float(N_MAX) if K_ONLY else s_), k_


def s_schedule():
    return [sched_of_iter(i) for i in range(N_ITERS)]


CS_SLAVE = int(os.environ.get("CS_CSSLAVE", 1))


def cs_of_s(s_val):
    """Wave speed for the rung at continuous step count `s_val` -- the anneal's ONLY cost lever.

    The `N_s` homotopy is NOT a cost lever on its own: the field-substep budget is INVARIANT
    along it (`m_n = round(Delta_eta_n / deta_max)` sums to `eta_total / deta_max` however the
    elapsed conformal time is sliced -- measured, 4307 at every `s` from 2 to 8). The only way a
    low-`s` rung gets cheaper is for `deta_max ~ safety*dx/(cs*sqrt(3))` to GROW, i.e. for `cs`
    to shrink. Taking fewer/longer substeps at fixed `cs` instead is a CFL violation and diverges
    unconditionally (Route A, measured NON-FINITE at every multiplier and every `N_p`).

    How far `cs` may be cut is set by RELAXATION, not by CFL: the chunk's field must still reach
    the elliptic solution within ONE BullFrog step, i.e. `cs * Delta_eta_step >~ L_box`, giving
    `cs >~ L*N_p/eta_total = 0.1209*N_p` at this box. `cs = N_p/N_MAX` sits 3% above that, which
    is what makes the rule exactly the `8/s` speedup and not something weaker.

    VERIFIED AT PRODUCTION RESOLUTION (RES=256, dx=3.906), not extrapolated from the dx=7.8
    measurement -- the criterion is dx-independent BY DERIVATION, which is exactly the kind of
    plausible extrapolation that has burned this project before:
        N_p=2, cs=0.25: 1077 substeps (4.0x), k<0.1 max(1-r)=2.5e-07, max|P_ratio-1|=9.1e-04
        N_p=4, cs=0.50: 2153 substeps (2.0x), k<0.1 max(1-r)=2.2e-07, max|P_ratio-1|=4.2e-04
    and one notch BELOW threshold degrades sharply (N_p=4, cs=0.25: 1-r -> 2.3e-05, ~100x worse),
    confirming the bound is where the derivation puts it.

    `ceil` because at fractional `s` the binding step is the longest one, which is set by the
    number of FULL intervals; the newly-appended interval starts at ~zero length and cannot relax
    at any `cs`, but it also contributes ~nothing to the dynamics by construction.

    Phase 2 holds `s = N_MAX`, so `cs` is back to `CS_SPEED` there and the ENDPOINT MODEL IS
    IDENTICAL to the flat control's -- the comparison stays controlled.
    """
    if not CS_SLAVE:
        return CS_SPEED
    return CS_SPEED * min(1.0, math.ceil(s_val - 1e-9) / N_MAX)


def resolve_smooth(cosmo, s_val, dx, cs, dtype_num=64):
    """A `bullfrog.BullFrogSchedule` at CONTINUOUS step count `s_val`.

    Mirrors `bullfrog.resolve` exactly, with two substitutions from `smooth_step_schedule`:
    `bullfrog_schedule_smooth` for the weights at fractional `s`, and `subcycle_counts_minfree`
    for the substep counts. The latter relaxes `min_m >= 4` to `1` because the newly-appended
    step starts at ~zero length BY CONSTRUCTION -- the assertion would fire on the intended
    state, not on an error. The CFL bound itself is untouched.
    """
    sd = SS.bullfrog_schedule_smooth(cosmo, A_INI, 1.0, s_val, dtype_num=dtype_num, n_max=N_MAX)
    m_n, deta_n = SS.subcycle_counts_minfree(cosmo, sd["all_a"], dx, cs)
    return bullfrog.BullFrogSchedule(
        alpha=tuple(float(v) for v in sd["alpha"]),
        beta=tuple(float(v) for v in sd["beta"]),
        ddrift1=tuple(float(v) for v in sd["ddrift1"]),
        ddrift2=tuple(float(v) for v in sd["ddrift2"]),
        m_n=tuple(int(v) for v in m_n),
        deta_n=tuple(float(v) for v in deta_n),
        all_a=tuple(float(v) for v in sd["all_a"]),
        all_D=tuple(float(v) for v in sd["all_D"]))


def band_filter(kmag, k_max):
    """The reference's own taper, imported not re-derived: smoothstep over a FACTOR `TAPER_W` in
    k, log-centred on `k_max`."""
    return jnp.asarray(smoothstep_taper(kmag, k_max, TAPER_W))


def ghost_idx_of(origin):
    lo_x, lo_y, lo_z = (o - BUF for o in origin)
    return chunked.build_ghost_idx(lo_x, lo_x + NL, lo_y, lo_y + NL, lo_z, lo_z + NL,
                                   CO.GF, RES_GH)


def _core(cosmo, q_loc, q_gh, psi1_patch, W_patch, gp_ghost, gidx, sched, cs):
    """One chunk's OPEN-BOUNDARY core density at schedule `sched`, chunk identified by `gidx`.

    The chunk's ORIGIN enters only through `gidx` (traced index arrays), never as a Python
    constant, so ONE compiled function serves all 8 chunks instead of 8 -- the difference between
    2 and 16 compiles per `s` stop. See `chunked.build_ghost_idx`.
    """
    n = NL ** 3
    x, _a, _b, _c = chunked.run_chunk(
        cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
        q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
        NL, BOX_L, DX, RES_GH, BOX, DX_GH,
        0, NL, 0, NL, 0, NL,                    # ignored: `ghost_idx` supplies the real bounds
        A_INI, 1.0, sched.n_steps, cs=cs, shell_width=SHELL,
        chunk_size_local=CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
        apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
        warmstart_step0=WS0, warmstart_per_step=0, use_checkpoint=True, schedule=sched,
        ghost_idx=gidx)
    mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1), NL, BOX_L, CHUNK_LOCAL)[0]
    return (mesh / (n / NL ** 3))[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]


def main():
    t_all = time.time()
    devs = jax.local_devices()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    s_path = s_schedule()                      # [(s, k_max), ...]
    uniq = sorted(set(v for v, _ in s_path))
    print(f"=== open-BC chunked MAP, CONTINUOUS anneal [{TAG}]: {RES_G}^3 / {BOX:.0f} Mpc, "
          f"{CO.N_CHUNK**3} cores of {NC*DX:.0f} Mpc (+{BUF*DX:.0f} Mpc buf -> {NL}^3), "
          f"{len(devs)} GPUs ===", flush=True)
    kms = [k for _, k in s_path]
    print(f"    phase 1: s {S_START} -> {N_MAX} over {int(RAMP*100)}% of {N_ITERS} iters, "
          f"k_max slaved at {K_CAL:.4f}*s/{N_MAX}   ({len(uniq)} distinct s = "
          f"{2*len(uniq)} XLA compiles, shared across all {len(CO.chunk_origins())} chunks)",
          flush=True)
    print(f"    phase 2: s held at {N_MAX}, band opens {K_CAL:.4f} -> {K_TARGET:.4f} in "
          f"{N_BAND_STOPS} steps (NO compiles: the band is data)", flush=True)
    print(f"    k_max path: {min(kms):.4f} -> {max(kms):.4f}   taper: factor {TAPER_W} in k, "
          f"log-centred", flush=True)

    _d = onp.load(CO.CACHE / f"dL_true_{RES_G}.npy")
    _s0 = float(onp.std(_d))
    scale = (SIGMA_IC / _s0) if SIGMA_IC > 0 else 1.0
    _d_host = _d * scale
    del _d
    print(f"    IC amplitude: cached std={_s0:.4f}, scale={scale:.4g} -> std={_s0*scale:.4f}"
          + ("  (TRUE amplitude)" if SIGMA_IC <= 0 else "  (RESCALED -- near-linear mock)"),
          flush=True)
    import whitened_fourier_coords as wfc
    _ptp = CO.CACHE / f"p_target_{RES_G}_{int(BOX)}.npy"
    if _ptp.exists():
        _p_tgt = onp.load(_ptp)
    else:
        _pt, _w = wfc.build_p_target_grid(RES_G, BOX)
        _p_tgt = onp.asarray(_pt)
        for _b in (_pt, _w):
            try:
                _b.delete()
            except Exception:
                pass
        del _pt, _w
        onp.save(_ptp, _p_tgt)
    cal.assert_linear_amplitude(_d_host, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"],
                                label="truth delta_L", raise_on_fail=False, p_target_grid=_p_tgt)
    dL_true = jnp.asarray(_d_host)
    del _d_host

    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)
    origins = CO.chunk_origins()
    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
    scheds = {v: resolve_smooth(cosmo, v, DX, cs_of_s(v)) for v in uniq}
    gidx_of = {o: ghost_idx_of(o) for o in origins}
    for v in uniq:
        sc = scheds[v]
        print(f"      s={v:5.2f}: n_steps={sc.n_steps}  substeps={sc.total_substeps}  "
              f"fractions={['%.3f' % f for f in onp.diff(onp.asarray(sc.all_D))/ (sc.all_D[-1]-sc.all_D[0])]}",
              flush=True)

    # ---- mock at the PRODUCTION schedule (integer N_MAX), same open-BC forward the fit uses
    t0 = time.time()
    sched_max = scheds[float(N_MAX)]
    P_t, W_t, G_t = CO.global_pieces(dL_true)
    model_clean = onp.zeros((RES_G,) * 3)
    for i, o in enumerate(origins):
        # The mock DATA is always the full model: `s = N_MAX` AND `cs = CS_SPEED`, independent
        # of `CS_CSSLAVE`. `cs_of_s(N_MAX)` equals `CS_SPEED` anyway, but spelling it out keeps
        # the truth from ever inheriting a cost-motivated approximation.
        m = onp.asarray(_core(cosmo, q_loc, q_gh, CO.extract(P_t, o), CO.extract(W_t, o),
                              G_t, gidx_of[o], sched_max, CS_SPEED))
        model_clean[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = m
        del m
    del P_t, W_t, G_t
    gc.collect()
    rng = onp.random.default_rng(3)
    sigma = CO.NOISE_FRAC * float(onp.std(model_clean))
    data_j = jnp.asarray(model_clean + sigma * rng.normal(size=(RES_G,) * 3))
    print(f"    mock built in {time.time()-t0:.1f}s  sigma={sigma:.5g}", flush=True)
    cal.assert_evolved_is_nonlinear(model_clean, label="mock at z=0", raise_on_fail=False,
                                    p_target_grid=_p_tgt, boxsize=BOX)

    kmag_g = CO.kmag_of(RES_G, BOX)
    # geometric, not linear: the band starts at ~k_F and opens by a factor of ~24, so a
    # linear grid puts no bin centre inside the early band at all (it reported `nan`).
    kedges = onp.geomspace(kmag_g[kmag_g > 0].min(), K_TARGET, 17)
    kc = 0.5 * (kedges[1:] + kedges[:-1])
    B_true = onp.fft.rfftn(onp.asarray(dL_true) - float(jnp.mean(dL_true)))

    def diagnostics(dL):
        A = onp.fft.rfftn(onp.asarray(dL) - float(jnp.mean(dL)))
        r = []
        for i in range(len(kc)):
            m = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
            pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B_true[m]) ** 2))
            cx = float(onp.sum((A[m] * onp.conj(B_true[m])).real))
            r.append(float(cx / onp.sqrt(max(pa * pb, 1e-300))))
        return onp.array(r)

    cache, jit_cache = {}, {}

    def evaluator(s_val, k_max):
        """`(value, value_grad)` at continuous step count `s_val`, band `k_max(s_val)`."""
        key = (s_val, k_max)
        if key in cache:
            return cache[key]
        sched = scheds[s_val]
        # ONE forward and ONE gradient, shared by every chunk (the chunk enters as `gi`, traced)
        # AND cached on `s` alone -- the band is applied outside `run_chunk`, so opening it must
        # never trigger a recompile. `jit_cache` therefore outlives `cache`.
        if s_val not in jit_cache:
            cs_v = cs_of_s(s_val)          # a function of `s`, so the cache key stays `s` alone
            jit_cache[s_val] = (
                jax.jit(lambda p, w, g, gi, sc=sched, cv=cs_v:
                        _core(cosmo, q_loc, q_gh, p, w, g, gi, sc, cv)),
                jax.jit(jax.grad(
                    lambda p, w, g, gi, c, sc=sched, cv=cs_v:
                    jnp.sum(_core(cosmo, q_loc, q_gh, p, w, g, gi, sc, cv) * c),
                    argnums=(0, 1, 2))))
        fwd1, dot1 = jit_cache[s_val]
        F = band_filter(kmag_g, k_max)

        def assemble(P, W, G):
            M = jnp.zeros((RES_G,) * 3)
            pend = [(o, fwd1(jax.device_put(CO.extract(P, o), devs[i % len(devs)]),
                             jax.device_put(CO.extract(W, o), devs[i % len(devs)]),
                             jax.device_put(G, devs[i % len(devs)]),
                             jax.device_put(gidx_of[o], devs[i % len(devs)])))
                    for i, o in enumerate(origins)]
            for o, out in pend:
                M = jax.lax.dynamic_update_slice(M, jax.device_put(out, devs[0]),
                                                 (o[0], o[1], o[2]))
            return M

        def loss_and_cot(M):
            R = M - data_j
            Rf = jnp.fft.irfftn(F * jnp.fft.rfftn(R), s=(RES_G,) * 3)
            return (0.5 * float(jnp.sum(Rf ** 2)) / sigma ** 2,
                    jnp.fft.irfftn(F * jnp.fft.rfftn(Rf), s=(RES_G,) * 3) / sigma ** 2)

        def value(sv):
            lo, _ = loss_and_cot(assemble(*CO.global_pieces(s2d(sv))))
            return lo + 0.5 * float(jnp.sum((sv - jnp.mean(sv)) ** 2))

        def value_grad(sv):
            dL = s2d(sv)
            (P, W, G), vjp_pieces = jax.vjp(CO.global_pieces, dL)
            lo, cot = loss_and_cot(assemble(P, W, G))
            Pbar = jnp.zeros_like(P); Wbar = jnp.zeros_like(W); Gbar = jnp.zeros_like(G)
            pend = []
            for i, o in enumerate(origins):
                dev = devs[i % len(devs)]
                c = jax.device_put(jax.lax.dynamic_slice(cot, (o[0], o[1], o[2]),
                                                         (NC, NC, NC)), dev)
                pend.append((o, dot1(jax.device_put(CO.extract(P, o), dev),
                                     jax.device_put(CO.extract(W, o), dev),
                                     jax.device_put(G, dev),
                                     jax.device_put(gidx_of[o], dev), c)))
            for o, (gp, gw, gg) in pend:
                ii, jj, kk = CO.patch_index(o)
                I, J, K = (jnp.asarray(a) for a in onp.meshgrid(ii, jj, kk, indexing="ij"))
                Pbar = Pbar.at[I, J, K].add(jax.device_put(gp, devs[0]))
                Wbar = Wbar.at[I, J, K].add(jax.device_put(gw, devs[0]))
                Gbar = Gbar + jax.device_put(gg, devs[0])
            del pend
            g_dL = vjp_pieces((Pbar, Wbar, Gbar))[0]
            del Pbar, Wbar, Gbar, vjp_pieces
            _, vjp_s = jax.vjp(s2d, sv)
            prior = 0.5 * float(jnp.sum((sv - jnp.mean(sv)) ** 2))
            return lo + prior, vjp_s(g_dL)[0] + (sv - jnp.mean(sv))

        cache.clear()                 # closures only; the compiled pair lives in `jit_cache`
        cache[key] = (value, value_grad)
        return cache[key]

    sv = jnp.zeros((RES_G,) * 3)
    hist = []
    zc = RES_G // 2
    onp.save(FRAMES / "truth_slice.npy", onp.asarray(dL_true)[:, :, zc])
    onp.save(FRAMES / "data_slice.npy", onp.asarray(data_j)[:, :, zc])
    s_prev = None
    f = g = d = None
    gg = 0.0
    lr = None
    for it in range(N_ITERS):
        t_it = time.time()
        s_now, k_now = s_path[it]
        value, value_grad = evaluator(s_now, k_now)
        if (s_now, k_now) != s_prev:
            # The objective moved, so the conjugate-gradient state must be RESTARTED, not carried.
            # A CG state is only meaningful WITHIN one objective: `beta` differences two gradients
            # and `d` is conjugate w.r.t. the curvature that produced them. Carrying either across
            # a change of `(s, k_max)` silently mixes two different forward models.
            #
            # This was measured, not reasoned about (PHASE_RESULTS sec 24). The carried-state
            # version inflated low-k power 3-7x while `r` at the box fundamental collapsed
            # 0.99 -> 0.00 over 16 iterations -- textbook prior arbitrage, INSIDE the band it was
            # fitting, while the flat control (which never takes this branch) held r = 0.87-0.90
            # in the same fixed bins. The earlier "the line search Armijo-checks every trial, so a
            # stale direction can cost a halving but cannot produce an uphill move" reasoning was
            # true about the LOSS and irrelevant to the failure: the loss did descend the whole
            # time -- it descended toward an amplitude-inflated optimum.
            #
            # Cost, stated honestly so it is never re-optimized away: this is one extra gradient
            # at each of the ~49 stops. The anneal only earns that back once the low-`s` rungs are
            # genuinely cheap (`cs(s)`, below) -- the substep budget alone is INVARIANT in `s`.
            f, g = value_grad(sv)
            d = -g
            gg = float(jnp.vdot(g, g))
            if lr is None:
                lr = 0.1 * onp.sqrt(sv.size) / (onp.sqrt(gg) + 1e-30)
            s_prev = (s_now, k_now)
        ok = False
        for _try in range(10):
            st = sv + lr * d
            ft = value(st)
            if ft < f:
                _f2, gt = value_grad(st)
                beta = max(0.0, float(jnp.vdot(gt, gt - g)) / max(gg, 1e-300))
                gg = float(jnp.vdot(gt, gt))
                d = -gt + beta * d
                if float(jnp.vdot(d, -gt)) <= 0:
                    d = -gt
                sv, f, g, ok = st, ft, gt, True
                lr *= 1.7
                break
            lr *= 0.35
        dL_now = s2d(sv)
        r = diagnostics(dL_now)
        inb = kc <= k_now
        hist.append(dict(it=it, s=float(s_now), k_max=float(k_now), loss=float(f),
                         k=kc.tolist(), r=r.tolist(), ok=bool(ok), wall=time.time() - t_it))
        onp.save(FRAMES / f"slice_{it:03d}.npy", onp.asarray(dL_now)[:, :, zc])
        if SNAP_EVERY > 0 and (it % SNAP_EVERY == 0 or it == N_ITERS - 1):
            onp.save(FRAMES / f"dL3d_{it:03d}.npy", onp.asarray(dL_now).astype(onp.float32))
        print(f"    it {it:3d} [s={s_now:5.2f} k_max={k_now:.4f}] loss={f:.6e}  "
              f"r: min(in band)={r[inb].min() if inb.any() else float('nan'):+.4f}  "
              f"min(all)={r.min():+.4f}  ({time.time()-t_it:.0f}s)", flush=True)
    onp.save(FRAMES / "dL_final.npy", onp.asarray(s2d(sv)).astype(onp.float32))
    onp.save(FRAMES / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    with open(OUT / f"chunk_infer_{TAG}.json", "w") as fh:
        json.dump(dict(tag=TAG, res=RES_G, n_max=N_MAX, n_iters=N_ITERS, stops=N_STOPS,
                       ramp=RAMP, k_cal=K_CAL, k_target=K_TARGET, smooth=SMOOTH, sigma=sigma,
                       s_path=s_path, history=hist), fh, indent=1)
    print(f"\n    final loss = {f:.6e}   total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
