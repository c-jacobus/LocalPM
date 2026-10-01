"""Smooth `N_s` homotopy MAP: the step count grows CONTINUOUSLY while inference runs.

Replaces the discrete step ladder (`N_s` 1 -> 2 -> 4), whose measured failure mode
(`LADDER_RESULTS.md` sec 4) is that each jump changes the forward model discontinuously and
re-settles the optimizer into a worse basin: the `0.305-0.701` shell peaks at +0.209 inside the
`N_s=1` rung and ends at +0.137, against +0.202 for a cold-start direct solve.

The homotopy (`smooth_step_schedule.py`): append a zero-length step at the END of the schedule,
grow it while the existing steps shrink, until all `N+1` are equal -- which IS the `N+1`-step
schedule -- then repeat. One scalar `s` in `[1, N_max]` parameterizes the whole path;
`s` integer reproduces the standard uniform schedule bit-identically (verified, `1e-16`).

NOTHING ELSE CHANGES ALONG THE PATH. `N_g` is fixed at the final mesh and `k_max` at the final
band, so there is no prolongation, no spectral truncation, and therefore none of the Gibbs
ringing the resolution ladder showed (`ladder_ringing_diag.py`: 23x the truth's ACF lobe at rung
0 exit). This isolates the step axis completely.

TWO IMPLEMENTATION FACTS THAT SHAPE THE DESIGN, both measured rather than assumed:

  * `s` must be QUANTIZED. `_build_jitted_loop` bakes the per-step substep counts into the trace,
    so every distinct `s` costs one XLA compile. `N_STOPS` values, not one per iteration.
  * the L-BFGS curvature history is NOT reset at an `s` change. A continuation method's premise
    is that the objective changes little between stops, so the stored pairs remain approximately
    valid -- and resetting every few iterations would cripple the optimizer, which is the
    opposite of the intent. The step is Armijo-checked against the CURRENT objective either way,
    so a stale pair can cost a line-search halving but cannot produce an uphill move.

Schedule of `s`: ramp over the first `RAMP_FRAC` of the budget, then HOLD at `N_max` for the
rest. The hold exists because the discrete ladder's other measured failure was a starved final
model (38 gradients against the direct arm's 213); a homotopy that arrives at the true model with
no budget left would reproduce it.

Usage: python3 heft_smooth_ns_movie.py <total_iters> [n_bar] [n_s_final] [n_q] [n_stops]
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

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm import hyperbolic
from hyppm.inference.heft_rsd_forward import build_q_grid, LOS, CS, WORDER
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, rAcosdphi_by_kshell, summarize_r, _ip, \
    backtracking_step
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS, med_abs_dphi
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt, fft_2lpt_psi1
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import (deposit_los_gauss_exact, deposit_plain, deposit_los_dispersion,
                            build_los_svd_basis, deposit_los_svd, deposit_los_svd_multi)
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.run_no_split_smooth import run_no_split_at_s
from hyppm.inference.ladder_schedule import kmax_for_ngrid

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/smooth_ns_movie")
BOX = float(os.environ.get("SMOOTH_BOXSIZE", "250.0"))
RES = int(os.environ.get("SMOOTH_RES", "128"))   # env override for smoke tests
TRUE_BIAS = ARMS["full"]
TRUE_DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
RAMP_FRAC = 0.60
STRIDE = 4


# Which LOS-dispersion deposit to use. `svd3`/`svd5` are the rank-M SVD factorizations of the
# tap-vs-sigma kernel matrix (`paint_deposit.build_los_svd_basis`): 4 and 6 scatters instead of
# the exact stencil's 21, measured 2.98x and 2.32x faster per gradient at equal or better
# accuracy, and 9-16x closer to the exact gradient than Gauss-Hermite. See PAINT_SPEED.md.
DEPOSIT = os.environ.get("HEFT_DEPOSIT", "svd5m")
USE_JIT = os.environ.get("HEFT_JIT", "0") == "1"


def make_forward_at_s(cosmo, res, boxsize, a_ini, a_end, lam, n_q, n_max, svd_sigma=None):
    """Same forward model as `heft_rsd_forward.make_rsd_forward`, with `s` as an ARGUMENT."""
    q_grid = build_q_grid(res, boxsize)
    q_flat = q_grid.reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / boxsize))
    growth = float(a_end * cosmo.Dplusda(a_end))
    aH = a_end * 100.0 * float(cosmo.E(a_end))

    _basis = [None]

    def _ensure_basis(sigma_x):
        if _basis[0] is None:
            import numpy as _onp
            sg = _onp.asarray(jax.lax.stop_gradient(sigma_x))
            _basis[0] = build_los_svd_basis(sg, boxsize / res, n_cells=24,
                                            n_modes=int(DEPOSIT[3:].rstrip("m"))
                                            if DEPOSIT.startswith("svd") else 3)

    def composite(s_hat, bias_vec, disp, s, with_real=False):
        """`delta_g^s` (redshift space). With `with_real=True` also returns the REAL-space
        `delta_g`: the same advected bias weights deposited at the unshifted Eulerian positions
        with a plain TSC kernel -- no `v_par/aH` shift and no line-of-sight dispersion, which is
        what "real space" means for this tracer. Diagnostic only; the likelihood never sees it."""
        delta_L = jnp.fft.irfftn(s_hat, s=(res, res, res))
        psi_1 = fft_2lpt_psi1(delta_L, boxsize)
        out = run_no_split_at_s(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, boxsize, res,
                                a_ini, a_end, s, cs=CS, tau=tau, dtype_num=64, worder=WORDER,
                                n_max=n_max)
        psi_tot = wrap_pm_diff(out["pos"] - q_flat, boxsize)
        x_real = q_flat + psi_tot
        v_par = jnp.sum(out["pi"] * LOS, axis=-1, keepdims=True) * growth
        pos_s = x_real + v_par * LOS
        ops = build_operators_jax(delta_L, boxsize, lam)
        sigma_x = (sigma_v_lagrangian(ops, **disp) / aH).reshape(-1)
        if DEPOSIT.startswith("svd"):
            _ensure_basis(sigma_x)
        w = sum(bias_vec[n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
        # EXACT cell-integrated Gaussian stencil, not Gauss-Hermite quadrature. GH deposits a
        # sum of n_q DELTA functions, and at this sigma/dx its three dominant nodes carry 93.7%
        # of the mass at offsets 0 and +-1.54 cells -- so every wall and filament came out
        # TRIPLY IMAGED (one unmoved, one forward, one back), visible directly in the rendered
        # slices. Its kernel peak is also sigma-INDEPENDENT (0.3429 at every sigma tested), i.e.
        # it was not smoothing at all, it was making copies. See `paint_deposit`. n_cells=16
        # spans +-31.25 Mpc/h; mass is renormalized per particle so truncation conserves it.
        # n_cells=10 spans +-19.5 Mpc/h: 7.5 sigma at the median sigma_x, 3.0 sigma at its p99,
        # 1.7 sigma for the <1% extreme tail (whose kernel is then slightly narrowed by the
        # per-particle renormalization -- mass still exact). 21 scatters instead of 33, chosen
        # because the deposit's VJP is now the dominant cost of a gradient: at n_cells=16 an
        # L-BFGS iteration measured 46 s against 15 s for the Gauss-Hermite version.
        if DEPOSIT.endswith("m"):
            # shared-stencil multi-channel scatter: one stencil construction for all M+1
            # channels and both VJPs. Measured 7.90x faster gradient than the exact stencil at
            # n_cells=16 and numerically identical to the separate-scatter SVD (1.1e-14).
            d_s = deposit_los_svd_multi(pos_s, w, sigma_x, res, boxsize, _basis[0])
        elif DEPOSIT.startswith("svd"):
            d_s = deposit_los_svd(pos_s, w, sigma_x, res, boxsize, _basis[0], worder=WORDER)
        elif DEPOSIT == "gh7":
            d_s = deposit_los_dispersion(pos_s, w, LOS, sigma_x, res, boxsize, n_q=7,
                                         worder=WORDER)
        else:
            d_s = deposit_los_gauss_exact(pos_s, w, LOS, sigma_x, res, boxsize,
                                          n_cells=int(DEPOSIT.replace("exact", "")),
                                          worder=WORDER)
        if not with_real:
            return d_s
        return d_s, deposit_plain(x_real, w, res, boxsize, worder=WORDER)
    return composite


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 210
    n_bar = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0e-4
    n_s_final = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    n_q = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    n_stops = int(sys.argv[5]) if len(sys.argv) > 5 else 25
    # "fixed" is the CONTROL arm: identical code, mock, noise, taper, preconditioner and cold
    # start, with `s` pinned at `n_s_final` for every iteration. The only difference between the
    # two arms is whether the step count travels, which is the thing being tested.
    mode = sys.argv[6] if len(sys.argv) > 6 else "smooth"
    # Does carrying the L-BFGS curvature history across an `s` change help or poison it? The
    # 43-stop run froze (`r[unw]` 0.1437 -> 0.1388 over 190 iterations while accepting
    # full-length steps), which is the signature of a direction built from stale pairs. With 3.4
    # iterations per stop, EVERY pair in a 10-deep history spans a model change. Testable, so
    # tested rather than argued.
    reset_hist = os.environ.get("SMOOTH_RESET", "0") == "1"
    out = OUT if mode == "smooth" else Path(f"{OUT}_{mode}")
    if os.environ.get("SMOOTH_SUFFIX"):
        out = Path(f"{out}_{os.environ['SMOOTH_SUFFIX']}")
    out.mkdir(parents=True, exist_ok=True)

    dx = BOX / RES
    R_L = 2.0 * dx
    lam = onp.pi / R_L
    k_max = float(kmax_for_ngrid(RES, BOX))
    taper_w = 6.0                      # the amendment that fixed the ringing; held fixed here
    cosmo = hc.build_cosmo()
    fwd = make_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, lam, n_q, n_s_final)

    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    t0 = time.time()
    d_clean, d_clean_real = jax.lax.stop_gradient(
        fwd(s_true, TRUE_BIAS, TRUE_DISP, float(n_s_final), with_real=True))
    d_clean.block_until_ready()
    var_d = float(jnp.var(d_clean))
    noise_var = 1.0 / (n_bar * dx ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    D_data = jnp.fft.rfftn(d_target)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_edges = onp.geomspace(2 * onp.pi / BOX, onp.pi * RES / BOX * 1.001, 6)
    w_H = hermitian_weight((RES, RES, RES // 2 + 1))
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    # `tslaved`: slave the fitted band to `s` the way sec 2.1 slaves it to `N_g`.
    # MEASURED justification (see LADDER_RESULTS.md sec 8): the transfer of the s-step model
    # relative to the s=8 one, T = sqrt(P_s/P_8), is 0.99 only for k < 0.042 at s=1, and falls to
    # 0.51 by k~0.76 -- all INSIDE the fixed band this script otherwise fits. A model that
    # under-transfers by 1/T invites the MAP to inflate delta_L by T^-1 at those modes and pocket
    # the likelihood gain for a finite prior cost: this project's standing T(k) prior-arbitrage
    # rule, now on the step axis. The design calls N_s a "pure high-k homotopy" with ~zero low-k
    # error (sec 1.1), which is true -- and is exactly why annealing it against a FIXED high-k
    # band is the worst case. `k_max(s) = k_final * s / N_max` tracks the measured T ~ 0.99
    # boundary (0.05, 0.10, 0.20, 0.40 at s = 1, 2, 4, 8) and lands on the final band at s=N_max.
    k_corner = onp.pi * RES / BOX          # axis Nyquist; modes exist to sqrt(3) x this
    N_BAND_STOPS = 24

    def sched_of_iter(it):
        """(s, k_max) along the run.

        `tslaved`  : phase 1 anneals `s` with `k_max` slaved to it; phase 2 holds both.
        `tslavedfull`: phase 1 identical, then phase 2 keeps OPENING the band at `s = N_max`,
                       from the calibrated `k_Nyq/4` cap out to the axis Nyquist. Once `s` has
                       reached the production step count the model is exact (T = 1 by
                       construction), so nothing licenses stopping the band at `k_Nyq/4` -- that
                       cap came from the transfer calibration, which no longer binds.
        """
        u = it / max(total - 1.0, 1.0)
        ramp = RAMP_FRAC if mode in ("tslaved", "tslavedfull") else 0.0
        if mode == "fixed":
            return float(n_s_final), k_max
        if u <= ramp or ramp == 0.0:
            v = min(it / max(ramp * total, 1.0), 1.0) if ramp > 0 else 1.0
            raw = 1.0 + (n_s_final - 1.0) * v
            q = onp.round((raw - 1.0) / (n_s_final - 1.0) * (n_stops - 1)) / (n_stops - 1)
            s = 1.0 + (n_s_final - 1.0) * float(q)
            km = k_max * (s / n_s_final) if mode in ("tslaved", "tslavedfull") else k_max
            return s, km
        if mode != "tslavedfull":
            return float(n_s_final), k_max
        v = (u - ramp) / (1.0 - ramp)
        j = int(onp.round(v * (N_BAND_STOPS - 1)))
        return float(n_s_final), k_max + (k_corner - k_max) * (j / (N_BAND_STOPS - 1.0))

    def band_for(km):
        Wl = smoothstep_taper(kmag, km, taper_w)
        return jnp.asarray((Wl ** 2) * w_H)

    print(f"=== N_s homotopy [{mode}]: L={BOX} RES={RES} dx={dx:.4f} z=0 ===")
    if mode == "fixed":
        print(f"    CONTROL ARM: s pinned at {n_s_final} for all {total} iterations (no homotopy)")
    else:
        print(f"    s: 1 -> {n_s_final} over the first {RAMP_FRAC:.0%} of {total} iterations, "
              f"then HELD at {n_s_final}; {n_stops} quantized stops "
              f"(spacing {(n_s_final-1)/(n_stops-1):.4f} in s = {n_stops} XLA compiles)")
    if mode in ("tslaved", "tslavedfull"):
        print(f"    N_g={RES} FIXED; k_max SLAVED to s as k_cap*s/{n_s_final} "
              f"({k_max/n_s_final:.4f} -> {k_max:.4f}), from the measured transfer T(k; s)")
        if mode == "tslavedfull":
            print(f"    then phase 2 keeps OPENING the band at s={n_s_final}: "
                  f"{k_max:.4f} -> {k_corner:.4f} (axis Nyquist) in {N_BAND_STOPS} stops")
    else:
        print(f"    N_g={RES} and k_max={k_max:.4f} FIXED throughout -- no prolongation, no "
              f"spectral truncation, so no Gibbs mechanism")
    print(f"    R_L={R_L:.4f} Mpc/h, taper width={taper_w} (dlnk={onp.log(taper_w):.2f}), "
          f"n_q={n_q}, deposit={DEPOSIT}, jit={USE_JIT}")
    print(f"    one forward = {time.time()-t0:.1f}s | var={var_d:.4e} | noise_var={noise_var:.4e}"
          f" (rms noise/signal = {onp.sqrt(noise_var/var_d):.2f})", flush=True)



    def make_f(s, km):
        Wl = band_for(km)

        def f(xx):
            rk = jnp.fft.rfftn(fwd(x2s(xx), TRUE_BIAS, TRUE_DISP, s)) - D_data
            return -(log_prior(xx) - 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2))
        if USE_JIT:
            # Measured 1.46x on a gradient, agreeing to 1.9e-14. Two mechanisms: XLA dead-code
            # elimination (the forward is otherwise run eagerly, so anything computed and
            # discarded is actually executed) and removal of per-op eager dispatch. One-off
            # compile is ~60 s for the gradient, amortized over a few hundred iterations.
            # Safe here because `run_no_split_smooth.frozen_schedule_at_s` resolves the BullFrog
            # schedule to Python floats OUTSIDE the trace -- this program's "Obstacle 1"
            # (`onp.asarray` on a traced value) is what would otherwise bite.
            jf = jax.jit(f)
            return jf, jax.jit(jax.value_and_grad(f))
        return f, jax.value_and_grad(f)

    f_fin, vg_fin = make_f(float(n_s_final), k_max)  # preconditioner at the FINAL model/band
    mass = build_mass_for_config(lambda xx: -(f_fin(xx) - log_prior(xx)), x_true, kmag, k_edges,
                                 RES, BOX)

    # k-binned diagnostics for the figure's bottom row. Shell-aggregate power and cross-power
    # FIRST, then ratio (this project's standing rule) -- a per-mode ratio of two complex
    # amplitudes is dominated by low-k sample-variance outliers.
    k_corner_max = onp.sqrt(3.0) * k_corner
    kb_edges = onp.geomspace(2 * onp.pi / BOX * 0.999, k_corner_max * 1.001, 23)
    kb_idx = onp.digitize(kmag.ravel(), kb_edges) - 1
    kb_ok = (kb_idx >= 0) & (kb_idx < len(kb_edges) - 1)
    kb_w = (w_H.ravel())[kb_ok]
    kb_i = kb_idx[kb_ok]
    kb_n = onp.bincount(kb_i, weights=kb_w, minlength=len(kb_edges) - 1)
    kb_cen = onp.sqrt(kb_edges[:-1] * kb_edges[1:])
    D_truth = onp.fft.rfftn(onp.asarray(d_clean)).ravel()[kb_ok]
    S_truth = onp.asarray(s_true).ravel()[kb_ok]

    def _ratios(a_hat, b_hat):
        pa = onp.bincount(kb_i, weights=kb_w * onp.abs(a_hat) ** 2,
                          minlength=len(kb_edges) - 1)
        pb = onp.bincount(kb_i, weights=kb_w * onp.abs(b_hat) ** 2,
                          minlength=len(kb_edges) - 1)
        xr = onp.bincount(kb_i, weights=kb_w * onp.real(a_hat * onp.conj(b_hat)),
                          minlength=len(kb_edges) - 1)
        good = (kb_n > 0) & (pa > 0) & (pb > 0)
        pr = onp.where(good, pa / onp.where(pb > 0, pb, 1.0), onp.nan)
        rr = onp.where(good, xr / onp.sqrt(onp.where(good, pa * pb, 1.0)), onp.nan)
        return pr, rr

    # TWO slice planes, and the distinction matters. `zc` fixes z, giving the TRANSVERSE x-y
    # plane -- the line of sight is then perpendicular to the page, so neither the coherent
    # `v_par/aH` shift nor the Fingers-of-God dispersion can appear in it at all (they move mass
    # into and out of the slice). `yc` fixes y, giving the x-z plane with the LOS VERTICAL, which
    # is the only view in which redshift-space distortion is visible. Measured amplitudes at this
    # config: coherent shift rms 2.96 Mpc/h = 1.51 cells (p99 8.1), FoG sigma_x median 2.61
    # Mpc/h = 1.33 cells, rising to 11.7 Mpc/h = 6.0 cells in the densest regions.
    zc, yc = RES // 2, RES // 2
    frames, frames_real, frames_los, frames_real_los, meta = [], [], [], [], []
    x = s2x(draw(onp.random.default_rng(7))).at[0, 0, 0].set(0.0)

    def snap(it, xx, s, km, nlp):
        f3s, f3r = jax.lax.stop_gradient(
            fwd(x2s(xx), TRUE_BIAS, TRUE_DISP, s, with_real=True))
        fit3 = onp.asarray(f3s)
        tbl = rAcosdphi_by_kshell(x2s(xx), s_true, kmag, k_edges)
        pr_l, r_l = _ratios(onp.fft.rfftn(fit3).ravel()[kb_ok], D_truth)
        pr_i, r_i = _ratios(onp.asarray(x2s(xx)).ravel()[kb_ok], S_truth)
        f3r_np = onp.asarray(f3r)
        frames.append(fit3[:, :, zc].astype(onp.float32))
        frames_real.append(f3r_np[:, :, zc].astype(onp.float32))
        frames_los.append(fit3[:, yc, :].astype(onp.float32))
        frames_real_los.append(f3r_np[:, yc, :].astype(onp.float32))
        meta.append({"it": int(it), "s": float(s), "n_g": RES, "k_max": float(km),
                     "n_s": float(s), "nlp": float(nlp),
                     "cos": [(0.0 if not onp.isfinite(t[5]) else float(t[5])) for t in tbl],
                     "med": med_abs_dphi(x2s(xx), s_true, kmag, k_edges),
                     "pk_late": [None if not onp.isfinite(v) else float(v) for v in pr_l],
                     "r_late": [None if not onp.isfinite(v) else float(v) for v in r_l],
                     "pk_ini": [None if not onp.isfinite(v) else float(v) for v in pr_i],
                     "r_ini": [None if not onp.isfinite(v) else float(v) for v in r_i]})

    # --- continuation L-BFGS: the objective is rebuilt whenever `s` moves; the curvature
    # history is deliberately carried across the change (see module docstring).
    s_cur, km_cur = sched_of_iter(0)
    f_i, vg_i = make_f(s_cur, km_cur)
    f_cur = float(f_i(x))
    G = jnp.conj(vg_i(x)[1])
    s_hist, y_hist, rho_hist = [], [], []
    lr0, t_run, n_compiles = 1.0, time.time(), 1
    snap(-1, x, s_cur, km_cur, f_cur)
    print(f"  start: s={s_cur:.4f} k_max={km_cur:.4f} loss={f_cur:.6e}", flush=True)
    for it in range(total):
        s_new, km_new = sched_of_iter(it)
        if (s_new != s_cur) or (km_new != km_cur):
            s_cur, km_cur, n_compiles = s_new, km_new, n_compiles + 1
            f_i, vg_i = make_f(s_cur, km_cur)
            f_cur = float(f_i(x))          # re-anchor: the objective is a different function now
            G = jnp.conj(vg_i(x)[1])
            if reset_hist:
                s_hist, y_hist, rho_hist = [], [], []
        q = G
        alphas = []
        for s_v, y_v, r_v in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = r_v * _ip(s_v, q); q = q - a_i * y_v; alphas.append(a_i)
        z = q / mass
        if y_hist:
            den = _ip(y_hist[-1], y_hist[-1] / mass)
            g = _ip(s_hist[-1], y_hist[-1]) / den if den > 0 else 1.0
            if g > 0:
                z = z * g
        for (s_v, y_v, r_v), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = r_v * _ip(y_v, z); z = z + s_v * (a_i - b_i)
        slope = -_ip(G, z)
        if slope >= 0:
            s_hist, y_hist, rho_hist = [], [], []
            z = G / mass; slope = -_ip(G, z)
        x_new, f_new, lr_used = backtracking_step(f_i, x, f_cur, z, slope, lr0)
        if lr_used == 0.0:
            print(f"  it={it:4d}  line search failed at s={s_cur:.4f}; stopping", flush=True)
            break
        G_new = jnp.conj(vg_i(x_new)[1])
        sv, yv = x_new - x, G_new - G
        sy = _ip(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(_ip(sv, sv) * _ip(yv, yv), 1e-300)):
            s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
            if len(s_hist) > 10:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        x, f_cur, G, lr0 = x_new, f_new, G_new, 1.0
        if it % STRIDE == 0:
            snap(it, x, s_cur, km_cur, f_cur)
        if it % 10 == 0 or it == total - 1:
            tbl = rAcosdphi_by_kshell(x2s(x), s_true, kmag, k_edges)
            rm, rw, rmin = summarize_r(tbl)
            print(f"  it={it:4d}  s={s_cur:6.4f}  loss={f_cur:12.6e}  r[unw]={rm:.6f} "
                  f"r[worst]={rmin:.6f}  lr={lr_used:.2e}  |hist|={len(s_hist)}  "
                  f"({time.time()-t_run:.0f}s)", flush=True)

    print(f"\n... {len(frames)} frames, {n_compiles} schedule compiles, "
          f"{time.time()-t_run:.0f}s", flush=True)
    onp.savez_compressed(out / "frames.npz", truth=onp.asarray(d_clean)[:, :, zc].astype(
        onp.float32), data=onp.asarray(d_target)[:, :, zc].astype(onp.float32),
        x_final=onp.asarray(x),
        truth_real=onp.asarray(d_clean_real)[:, :, zc].astype(onp.float32),
        truth_los=onp.asarray(d_clean)[:, yc, :].astype(onp.float32),
        truth_real_los=onp.asarray(d_clean_real)[:, yc, :].astype(onp.float32),
        **{f"f{i}": a for i, a in enumerate(frames)},
        **{f"g{i}": a for i, a in enumerate(frames_real)},
        **{f"h{i}": a for i, a in enumerate(frames_los)},
        **{f"j{i}": a for i, a in enumerate(frames_real_los)})
    (out / "meta.json").write_text(json.dumps(
        {"res": RES, "boxsize": BOX, "dx": dx, "z": 0.0, "n_bar": n_bar, "noise_var": noise_var,
         "var_d": var_d, "noise_frac": noise_var / var_d, "R_L": R_L, "lam": lam, "n_q": n_q,
         "n_s_final": n_s_final, "n_stops": n_stops, "ramp_frac": RAMP_FRAC,
         "taper_width": taper_w, "k_max": k_max, "n_compiles": n_compiles, "mode": mode,
         "reset_hist": reset_hist, "n_stops_req": n_stops,
         "sigma_v_kms": 300.0, "sigma_x_med_cells": 3.0 / dx,
         "wall_s": time.time() - t_run, "k_edges": [float(v) for v in k_edges],
         "kb_cen": [float(v) for v in kb_cen], "k_corner": float(k_corner),
         "rungs": [{"n_s": n_s_final, "n_g": RES, "k_max": k_max, "iters": total,
                    "taper_width": taper_w}], "meta": meta}, indent=1))
    print(f"saved {out}\nDONE", flush=True)


if __name__ == "__main__":
    main()
