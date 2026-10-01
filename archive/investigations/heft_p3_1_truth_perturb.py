"""Start AT (or near) the truth and watch the phases. Config-portable; built for RES=128.

At RES=128/dx=0.25 both dynamics arms started from a fresh prior draw collapsed to `r ~ 0` with
`A(k) ~ 0.94-1.07` -- amplitude reproduced, phase entirely absent. That leaves two very different
readings, which a cold start cannot distinguish:

  (a) COLD-START FAILURE. The truth IS a good point (a local optimum, or close to one), and the
      optimizer simply cannot find it from a random draw in this regime. Then starting at the truth
      should STAY there, and the `r~0` result is about search, not about the posterior.
  (b) THE TRUTH IS NOT FAVOURED. The landscape genuinely does not prefer the truth at this
      configuration, so even starting exactly on it the optimizer walks away toward the same
      amplitude-matched/phase-free solution. Then `r~0` is a statement about the model+noise, not
      about search difficulty.

Design: identical to the RES=16 "start at truth" test that settled the analogous question there
(where the answer was that the MAP genuinely differs from the truth at `noise_frac=1e-4` but sits
on it at `1e-6`). Three starts -- exactly at truth, and truth plus a small/moderate perturbation --
so the basin's own width is visible too.

Reported with the statistic set that survives the Cauchy-Schwarz correction (PHASE_RESULTS.md):
`cos(dphi)` and `med|dphi|` for PHASE, `<a>` and `sd(a)/<a>` for AMPLITUDE. Shell-aggregated `r` is
shown only for continuity -- it conflates the two and is bounded below 1 by shell width alone.
"""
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
from hyppm.inference.heft_p3_1_map import (build_mass_for_config, rAcosdphi_by_kshell, run_map_lbfgs, summarize_r,
                           assert_descent_direction)
from heft_p3_1_r_decomposition import decompose, report

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def make_loglik_kmax(forward, d_target, noise_var, kmag, k_max):
    """Likelihood on the BAND-LIMITED residual: modes with `k > k_max` are removed before the norm.

    Why this matters at RES=128/dx=0.25: the top shell (`k = 5.5-12.6 h/Mpc`) is where all the
    phase loss occurs, but it is ALSO beyond where the model is meaningful (`sigma(delta_L)=5.03`,
    `min(delta_L)=-24.8`). So the loss there could be the model being asked to represent something
    it cannot, rather than a genuine information limit. Cutting the likelihood at `k_max` and
    re-running the truth-start test discriminates:
      * shells 1-4 still hold and the run is clean -> the top-shell loss was a k_max/validity
        artifact, and the honest headline is "phase is recoverable everywhere the model is valid";
      * shells 1-4 DEGRADE once the top shell no longer absorbs prior penalty -> the top shell was
        acting as a SINK, and its loss was protecting the rest, which is a different and more
        interesting story."""
    mask = jnp.asarray((kmag <= k_max).astype(float))
    res = kmag.shape[0]

    def loglik(s_hat):
        resid = forward(s_hat) - d_target
        resid_f = jnp.fft.irfftn(jnp.fft.rfftn(resid) * mask, s=(res, res, res))
        return -0.5 * jnp.sum(resid_f ** 2) / noise_var

    return loglik


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-1
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    pert = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    k_max = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0   # 0 => no band limit
    # A second seed at the same `pert` distinguishes a genuinely SHARP transition from a ROUGH
    # region: at the transition the ordering went non-monotone (`pert=1.0` gave `-lnP=1.174e5`
    # while a cold start at the LARGER distance `1.395` gave a BETTER `9.169e4`), which is either
    # multiple basins of comparable depth or one anomalous run.
    pert_seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    mode = sys.argv[6] if len(sys.argv) > 6 else "add"   # "add" | "mix" (norm-preserving)

    dx = BOXSIZE / RES
    print(f"=== start-near-truth phase test: RES={RES}, BOXSIZE={BOXSIZE} (dx={dx:.4f}), "
          f"noise_frac={noise_frac:.1e}, pert={pert}, n_iters={n_iters} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * noise_frac + 1e-12

    k_vecs0 = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                               relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag0 = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs0)))
    if k_max > 0:
        n_keep = int((kmag0 <= k_max).sum())
        print(f"  BAND-LIMITED likelihood: k_max={k_max} h/Mpc keeps {n_keep:,} of "
              f"{kmag0.size:,} modes ({100*n_keep/kmag0.size:.2f}%)", flush=True)
        ll = make_loglik_kmax(forward, d_target, nv, kmag0, k_max)
    else:
        ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    vg = jax.value_and_grad(U)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    x_true = s2x(s_true)
    print(f"\n-lnP(truth) = {float(U(x_true)):.6e}   (pure prior if the residual is exactly zero: "
          f"{0.5*float(jnp.sum(jnp.abs(x_true)**2)):.6e})", flush=True)

    print("\n--- measuring preconditioner Fisher at this config ---", flush=True)
    mass = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)

    # `pert < 0` selects a COLD start (fresh prior draw). Reported on the SAME whitened distance
    # scale as the perturbations so the two are directly comparable: the perturbation is
    # `(N(0,1)+iN(0,1))*pert`, so `E|p|^2 = 2*pert^2` per mode and `|p| = pert*sqrt(2N)`. A fresh
    # prior draw differs from the truth by `E|dx|^2 = 4` per mode, i.e. an EQUIVALENT `pert` of
    # `sqrt(2) ~ 1.414` -- which is the number the basin radius has to be compared against.
    if mode == "mix":
        # NORM-PRESERVING ladder: x0 = sqrt(1-a^2)*x_true + a*x_rand, with `pert` read as `a`.
        # The additive ladder `x_true + N(0,pert^2)` is CONFOUNDED at large pert: per-component
        # variance becomes `1+pert^2`, so at pert=1.0 the start is sqrt(2) too large in amplitude
        # and carries 2x the prior penalty before the optimizer does anything. That is why a cold
        # prior draw (a VALID prior sample, at distance 1.395) scores BETTER than pert=1.0 -- the
        # apparent non-monotonicity was amplitude inflation, not landscape roughness.
        # This construction keeps |x0| statistically equal to |x_true| for every `a`, interpolates
        # truth (a=0) -> cold draw (a=1), and reduces to equivalent pert ~ a for small a.
        a = pert
        x_rand = s2x(draw(onp.random.default_rng(5 + pert_seed)))
        x0 = onp.sqrt(max(1.0 - a * a, 0.0)) * x_true + a * x_rand
    elif pert < 0:
        x0 = s2x(draw(onp.random.default_rng(5 + pert_seed)))
    elif pert > 0:
        p = (onp.random.default_rng(1 + 100 * pert_seed).normal(size=x_true.shape) +
             1j * onp.random.default_rng(2 + 100 * pert_seed).normal(size=x_true.shape)) * pert
        x0 = x_true + jnp.asarray(p)
    else:
        x0 = x_true
    n_modes = int(onp.prod(x_true.shape))
    d_whit = float(jnp.sqrt(jnp.sum(jnp.abs(x0 - x_true) ** 2)))
    print(f"  start distance |x0 - x_true| = {d_whit:.4e}  -> equivalent pert = "
          f"{d_whit/onp.sqrt(2*n_modes):.4f}  (cold start ~ 1.414)", flush=True)

    print(f"\n-lnP(start) = {float(U(x0)):.6e}", flush=True)
    report(decompose(x2s(x0), s_true, kmag, k_edges), f"START (pert={pert})")

    _, g0 = vg(x0)
    assert_descent_direction(U, x0, g0, mass, label=f", start pert={pert}")

    print(f"\n--- L-BFGS ({n_iters} iters) ---", flush=True)
    t0 = time.time()
    x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=f"p{pert}")
    print(f"  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n-lnP(final) = {float(U(x)):.6e}   vs truth {float(U(x_true)):.6e}", flush=True)
    rows = decompose(x2s(x), s_true, kmag, k_edges)
    report(rows, f"FINAL (pert={pert})")

    md = onp.array([r[8] for r in rows])
    cd = onp.array([r[5] for r in rows])
    ab = onp.array([r[6] for r in rows])
    print(f"\nSUMMARY  med|dphi| worst={md.max():.4f} rad   cos(dphi) worst={cd.min():.6f}   "
          f"<a> range=[{ab.min():.4f},{ab.max():.4f}]", flush=True)
    if pert == 0.0:
        if md.max() < 0.05 and float(U(x)) <= float(U(x_true)) * (1 + 1e-6):
            print(">>> The truth is (essentially) a stationary point: phases are RETAINED starting "
                  "from it, so the cold-start r~0 is a SEARCH failure, not a posterior statement.",
                  flush=True)
        else:
            print(">>> The optimizer WALKS AWAY from the truth and loses phase: the landscape does "
                  "not favour the truth at this configuration -- r~0 is about the model+noise, not "
                  "about search difficulty.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
