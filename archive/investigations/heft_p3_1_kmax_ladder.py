"""Does stepping `k_max` upward CARRY the previous stage's answer, or lose it?

The band-limited result established that a cold start (`pert = 1.3949`) recovers phase well inside
`k_max = 0.1` (`cos(dphi) = 0.878, 0.931`) where the full-`k` likelihood gets essentially nothing
(`0.360, 0.095`) -- band-limiting removes the nonlinear/advective modes that create the
multimodality. What was never tested is the step that makes it a usable strategy: **each stage's
basin has to contain the previous stage's answer.** If stage `n+1` walks away from what stage `n`
found, the ladder has no more reach than a cold start at stage `n+1` and the whole approach is dead.

This is also a direct de-risk of the L-1 (low-Lambda LEFTfield rung) design, which has the same
shape and the same failure mode, so the instrumentation follows that design's own prescription:

  * **Re-fit ALL modes jointly at every stage -- initialize, never freeze.** No mode is held fixed
    once included; each stage optimizes the full field and simply changes which modes the likelihood
    can see.
  * **Instrument `med|dphi|` on the ALREADY-INCLUDED shells at every stage**, not just the newly
    added ones. A stage that improves its new shells while quietly degrading the shells it inherited
    is tracking a wrong branch, and that is invisible if only the newest band is reported.

Reported per stage: `cos(dphi)` and `med|dphi|` per shell, plus the CARRY diagnostic -- the change
in `med|dphi|` on shells that were already inside the previous stage's band.
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, assert_descent_direction
from heft_p3_1_r_decomposition import decompose
from heft_p3_1_truth_perturb import make_loglik_kmax, TRUE_BIAS


def make_loglik_taper(forward, d_target, noise_var, kmag, k_max, width=1.5):
    """Band-limited likelihood with a SMOOTH taper instead of a hard mask.

    Motivation is a measured failure, not style: with a hard mask the modes outside the band get
    ZERO likelihood support, so the prior pulls them to zero and an early narrow stage ERASES
    whatever a warm start supplied above `k_max` (measured: `r[worst]` goes to `-0.211`). A taper
    leaves out-of-band modes partial support, so they are damped rather than deleted.

    The window is a smoothstep in `log k` spanning a factor `width` in `k` centred on `k_max`
    (`width=1.5` is the L-1 rung design's own prescription), applied to the RESIDUAL -- so the
    likelihood becomes `-0.5 |W(k) * resid_k|^2 / noise_var`, i.e. mode `k` is weighted by
    `W(k)^2`. `W` is real and isotropic, so it changes no phase by itself."""
    lo, hi = k_max / onp.sqrt(width), k_max * onp.sqrt(width)
    t = onp.clip((onp.log(onp.maximum(kmag, 1e-30)) - onp.log(lo)) / (onp.log(hi) - onp.log(lo)),
                 0.0, 1.0)
    W = jnp.asarray(1.0 - (t * t * (3.0 - 2.0 * t)))     # 1 below `lo`, 0 above `hi`
    res = kmag.shape[0]

    def loglik(s_hat):
        resid = forward(s_hat) - d_target
        rf = jnp.fft.irfftn(jnp.fft.rfftn(resid) * W, s=(res, res, res))
        return -0.5 * jnp.sum(rf ** 2) / noise_var

    return loglik


def main():
    # `nbar=<value>` selects REAL Poisson tracer noise (`nv = 1/(nbar*dx^3)`) plus an actual noise
    # REALIZATION -- both matter, and the ladder has to be checked against them: band-limiting is a
    # statement about which modes the likelihood sees, and at real noise the low-k band the ladder
    # depends on is the band where a white-noise realization has the least relative power, so the
    # strategy could plausibly get better OR worse. Bare float keeps the placeholder convention.
    arg1 = sys.argv[1] if len(sys.argv) > 1 else "1e-1"
    nbar = float(arg1.split("=")[1]) if arg1.startswith("nbar=") else None
    noise_frac = None if nbar else float(arg1)
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    ladder = [float(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3
                                 else ["0.1", "0.2", "0.4", "0.0"])]  # 0.0 = full k, last stage
    start_mode = sys.argv[4] if len(sys.argv) > 4 else "cold"
    taper = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0   # 0 => hard mask; else factor in k

    dx = BOXSIZE / RES
    print(f"=== k_max LADDER: RES={RES}, BOXSIZE={BOXSIZE} (dx={dx:.4f}), "
          f"noise={arg1}, {n_iters} iters/stage, ladder={ladder}, start={start_mode}, "
          f"taper={taper} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get('HEFT_TRUTH_SEED', '0'))))
    d_target = jax.lax.stop_gradient(forward(s_true))
    if nbar is not None:
        nv = 1.0 / (nbar * dx ** 3)
        sig = float(jnp.var(d_target))
        d_target = d_target + jnp.asarray(
            onp.random.default_rng(1000).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
        print(f"  REAL noise: n_bar={nbar:.2e}, noise_var={nv:.4f}, Var(signal)={sig:.4f}"
              f"  -> per-voxel SNR={sig/nv:.4f}", flush=True)
    else:
        nv = float(jnp.var(d_target)) * noise_frac + 1e-12
    x_true = s2x(s_true)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    def U_full(x):
        return -(lpw(x) + make_loglik(forward, d_target, nv)(x2s(x)))

    print("\n--- measuring preconditioner Fisher (full k, used for every stage) ---", flush=True)
    mass = build_mass_for_config(lambda x: make_loglik(forward, d_target, nv)(x2s(x)),
                                 x_true, kmag, k_edges, RES, BOXSIZE)

    if start_mode == "cold":
        # COLD_SEED makes the cold start's own seed configurable, which is what lets the number of
        # DISTINCT BASINS be probed: the two-basin mass comparison only means something if there
        # are two. If five independent cold starts land in five basins, "the truth's basin holds
        # less mass than this other one" is unremarkable -- a small share of mass per basin is
        # exactly what calibration predicts when the mass is spread over many.
        x = s2x(draw(onp.random.default_rng(int(os.environ.get("COLD_SEED", "5")))))
    elif start_mode in ("wf", "wfrecon"):
        # COMBINING the two remedies. They address different things -- the ladder changes the
        # OBJECTIVE's band (removing the nonlinear modes that create the multimodality), the
        # initializer changes the STARTING POINT -- so there is no reason they should be
        # substitutes, and the ladder-from-cold already matching the best initializer on -lnP
        # makes the combination the obvious thing to try.
        from heft_p3_1_barrier_test import build_wf_start
        from heft_p3_1_lpt_recon import zeldovich_displacement, deposit_undisplaced
        from hyppm.inference.heft_diff_forward import WORDER
        k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)
        x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
        if start_mode == "wf":
            x = x_wf
        else:
            d_wf = onp.asarray(jnp.fft.irfftn(x2s(x_wf), s=(RES,) * 3))
            psi_wf = zeldovich_displacement(d_wf, BOXSIZE, RES, 12.5)
            rec = deposit_undisplaced(0.6 * psi_wf, d_wf, BOXSIZE, RES, WORDER)
            xr = onp.asarray(s2x(jnp.fft.rfftn(jnp.asarray(rec)))).copy()
            xw = onp.asarray(x_wf)
            for i in range(len(k_edges) - 1):
                m = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
                if m.sum() == 0:
                    continue
                a_ = onp.sqrt(onp.sum(onp.abs(xr[m]) ** 2))
                b_ = onp.sqrt(onp.sum(onp.abs(xw[m]) ** 2))
                if a_ > 0:
                    xr[m] *= (b_ / a_)
            x = jnp.asarray(xr)
    else:
        x = jnp.zeros_like(x_true)
    nm = int(onp.prod(x_true.shape))
    print(f"\nstart: equivalent pert = "
          f"{float(jnp.sqrt(jnp.sum(jnp.abs(x - x_true)**2)))/onp.sqrt(2*nm):.4f}  "
          f"(cold ~ 1.414)", flush=True)

    prev_md = None
    prev_kmax = 0.0
    for stage, kx in enumerate(ladder):
        if kx > 0 and taper > 0:
            ll = make_loglik_taper(forward, d_target, nv, kmag, kx, width=taper)
            n_keep = int((kmag <= kx).sum())
            tag = f"k_max={kx:g} (taper x{taper:g})"
        elif kx > 0:
            ll = make_loglik_kmax(forward, d_target, nv, kmag, kx)
            n_keep = int((kmag <= kx).sum())
            tag = f"k_max={kx:g}"
        else:
            ll = make_loglik(forward, d_target, nv)
            n_keep = kmag.size
            tag = "FULL k"
        print(f"\n===== stage {stage+1}: {tag}  ({n_keep:,}/{kmag.size:,} modes, "
              f"{100*n_keep/kmag.size:.2f}%) =====", flush=True)

        def U(xx, _ll=ll):
            return -(lpw(xx) + _ll(x2s(xx)))

        vg = jax.value_and_grad(U)
        _, g0 = vg(x)
        assert_descent_direction(U, x, g0, mass, label=f", stage{stage+1}")
        t0 = time.time()
        x = run_map_lbfgs(U, vg, x, mass, s_true, x2s, kmag, k_edges, n_iters,
                          label=f"s{stage+1}")
        rows = decompose(x2s(x), s_true, kmag, k_edges)
        cd = [r[5] for r in rows]
        md = [r[8] for r in rows]
        print(f"  ({time.time()-t0:.0f}s)  stage -lnP = {float(U(x)):.6e}   "
              f"FULL-k -lnP = {float(U_full(x)):.6e}", flush=True)
        print(f"  {'shell':>16} {'in band?':>9} {'cos(dphi)':>11} {'med|dphi|':>11} "
              f"{'d med|dphi|':>12}", flush=True)
        for i, r in enumerate(rows):
            kc = onp.sqrt(r[0] * r[1])
            inb = "new/in" if (kx == 0 or kc <= kx) else "outside"
            was = "inherited" if (prev_kmax > 0 and kc <= prev_kmax) else ""
            dmd = f"{md[i]-prev_md[i]:+12.4f}" if prev_md is not None else f"{'--':>12}"
            print(f"  [{r[0]:6.3f},{r[1]:6.3f}) {inb:>9} {cd[i]:11.4f} {md[i]:11.4f} {dmd}"
                  f"  {was}", flush=True)

        if prev_md is not None and prev_kmax > 0:
            worse = []
            for i, r in enumerate(rows):
                kc = onp.sqrt(r[0] * r[1])
                if kc <= prev_kmax and md[i] > prev_md[i] + 0.02:
                    worse.append((i + 1, prev_md[i], md[i]))
            if worse:
                print(f"  >>> CARRY FAILURE: inherited shell(s) DEGRADED: " +
                      ", ".join(f"sh{i} {a:.4f}->{b:.4f}" for i, a, b in worse), flush=True)
            else:
                print(f"  >>> CARRY OK: no inherited shell degraded by more than 0.02 rad.",
                      flush=True)
        prev_md, prev_kmax = md, (kx if kx > 0 else k_nyq)

    sv = os.environ.get("LADDER_SAVE")
    if sv:
        onp.save(sv, onp.asarray(x))
        print(f"\n  saved final field to {sv}", flush=True)
    print(f"\nFINAL full-k -lnP = {float(U_full(x)):.6e}", flush=True)
    print(f"  REFERENCE at RES=64/noise_frac=1e-1: truth start 1.992e4; WF start 4.038e4; "
          f"cold start (full k, no ladder) 9.19e4", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
