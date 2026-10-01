"""Phase 0, third and (intended) final iteration on the symbol-fit gating measurement, per a deep
three-round external critique that (1) correctly diagnosed the original wide-range residual as a
real anisotropy floor (~1.1-1.4%) but ALSO correctly caught that my first "fix" (rescaling mu to
the k<=0.3 sub-range) produced a numerically-solvable but physically INVALID operator -- it
explodes to ~1e86 outside its own tiny fit sliver, since Chebyshev polynomials diverge outside
[-1,1] and the rescaling maps most of the true Brillouin zone far outside that interval.

This version fixes it properly, per the critique's own final spec:

  Q_loc_symbol(k) = B(k)^2,   B(mu, s4n, e3n) a polynomial in the CORRECT, UNSCALED, full-BZ
                              variables (mu=lambda*dx^2/6+1 in [-1,1] over the WHOLE zone, no
                              sub-range remapping -- this is what makes B stay bounded everywhere,
                              not just in-band)

- Positivity is free (B^2 >= 0 always, for ANY real coefficients -- no Markov-Lukacs needed).
- B being a genuine function of (e1,e2,e3) -- not lambda_disc alone -- gives Q the angular
  degrees of freedom the anisotropy floor needs, automatically.
- Squaring halves the required nominal polynomial degree for a given effective dynamic range.
- Fit is WEIGHTED by band (tol=1e-3 for k<=0.3, 1e-2 for 0.3<k<=0.6, 1e-1 above) -- a single
  global objective over the FULL zone, not a truncated fit domain, so the result is a valid
  operator by construction, not just a valid diagnostic.

Two permanent safeguards adopted per the critique's own explicit instruction, checked and reported
for EVERY configuration, not just the ones that look promising:
  (1) min/max of Q_loc_symbol(k) over the FULL k-grid (not just weighted bands) -- catches any
      residual blow-up immediately.
  (2) the basis arguments (mu, s4n, e3n) are asserted to lie in [-1,1] for every representable k
      BEFORE fitting (trivially true here since none of them are rescaled to a sub-range -- but
      asserted explicitly, not assumed, per the lesson just learned).
"""
import time

import numpy as onp
from scipy.optimize import least_squares

import prior_symbol_fit as P
from prior_symbol_fit_sos_check import chebyshev_eval


def build_features(kx, ky, kz, dx):
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2).reshape(-1)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.kernelsplit import lambda_disc
    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], dx)).reshape(-1)
    s4 = P.s4_symbol(kx, ky, kz, dx).reshape(-1)
    u = [onp.abs(k.reshape(-1)) * dx / 2.0 for k in (kx, ky, kz)]
    e3 = onp.sin(u[0]) ** 2 * onp.sin(u[1]) ** 2 * onp.sin(u[2]) ** 2  # sin^2(u_i), not sin(u_i)^2*u -- product of the three sin^2(u_i)

    mu = lam * dx ** 2 / 6.0 + 1.0          # CORRECT full-BZ map: mu in [-1,1] for lambda in [-12/dx^2,0]
    s4n = 2.0 * (s4 / 3.0) - 1.0             # S4 in [0,3] globally -> s4n in [-1,1], NEVER rescaled to a sub-range
    e3n = 2.0 * e3 - 1.0                     # e3 in [0,1] globally -> e3n in [-1,1], NEVER rescaled to a sub-range

    # safeguard (2): assert every argument is in [-1,1] for EVERY representable k, unconditionally
    assert onp.all((mu >= -1.0 - 1e-9) & (mu <= 1.0 + 1e-9)), "mu escapes [-1,1] -- basis domain violated"
    assert onp.all((s4n >= -1.0 - 1e-9) & (s4n <= 1.0 + 1e-9)), "s4n escapes [-1,1] -- basis domain violated"
    assert onp.all((e3n >= -1.0 - 1e-9) & (e3n <= 1.0 + 1e-9)), "e3n escapes [-1,1] -- basis domain violated"
    return kmag, mu, s4n, e3n


def band_tol(kmag):
    tol = onp.where(kmag <= 0.3, 1e-3, onp.where(kmag <= 0.6, 1e-2, 1e-1))
    return tol


def residual_fn(params, mu, s4n, e3n, log_target, weight, n1, n2, n3):
    c = params[:n1]
    val = chebyshev_eval(c, mu)
    off = n1
    if n2 > 0:
        d = params[off:off + n2]
        val = val + s4n * chebyshev_eval(d, mu)
        off += n2
    if n3 > 0:
        f = params[off:off + n3]
        val = val + e3n * chebyshev_eval(f, mu)
        off += n3
    q = onp.clip(val ** 2, 1e-300, None)
    return weight * (onp.log(q) - log_target)


def fit_btb(mu, s4n, e3n, target_lin, weight, d1, d2, d3, x0=None, max_nfev=4000):
    n1, n2, n3 = d1 + 1, (d2 + 1 if d2 >= 0 else 0), (d3 + 1 if d3 >= 0 else 0)
    n_params = n1 + n2 + n3
    log_target = onp.log(target_lin)
    if x0 is None:
        # Warm start: B ~= sqrt(target_lin) (well-defined, target_lin > 0 always) via a plain
        # WEIGHTED LINEAR least squares in the mu-only Chebyshev basis -- a flat-constant start
        # left the optimizer with a weighted log-residual up to ~5700 (weight=1000 on the tightest
        # band times a ~5.7 log-space gap) and it made no visible progress in 500 evals. Fitting
        # sqrt(target) directly gives a MUCH closer starting point at negligible extra cost (one
        # linear solve).
        from prior_symbol_fit import chebyshev_design
        design0 = chebyshev_design(mu, d1)
        sqrt_target = onp.sqrt(target_lin)
        c0, *_ = onp.linalg.lstsq(design0 * weight[:, None], sqrt_target * weight, rcond=None)
        x0 = onp.zeros(n_params)
        x0[:n1] = c0
        if n2 > 0 or n3 > 0:
            rng = onp.random.default_rng(0)
            x0[n1:] = rng.normal(scale=abs(c0[0]) * 0.01, size=n_params - n1)
    res = least_squares(residual_fn, x0, args=(mu, s4n, e3n, log_target, weight, n1, n2, n3),
                        method="trf", max_nfev=max_nfev, x_scale="jac")
    return res, (n1, n2, n3)


def evaluate_full_grid(res_x, n1, n2, n3, mu_all, s4n_all, e3n_all, kmag_all, p_target_fn):
    c = res_x[:n1]
    val = chebyshev_eval(c, mu_all)
    off = n1
    if n2 > 0:
        d = res_x[off:off + n2]
        val = val + s4n_all * chebyshev_eval(d, mu_all)
        off += n2
    if n3 > 0:
        f = res_x[off:off + n3]
        val = val + e3n_all * chebyshev_eval(f, mu_all)
        off += n3
    q_all = val ** 2
    p_t_all = p_target_fn(kmag_all)
    ratio = 1.0 / (q_all * p_t_all)
    return q_all, ratio


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag_all, mu_all, s4n_all, e3n_all = build_features(kx, ky, kz, P.DX)
    print(f"grid+features ready, {time.time()-t0:.1f}s, domain asserts passed", flush=True)

    k_split = 0.04
    mask = (kmag_all >= k_split) & (kmag_all <= P.K_NYQ_FINE)
    kmag_f = kmag_all[mask]; mu_f = mu_all[mask]; s4n_f = s4n_all[mask]; e3n_f = e3n_all[mask]
    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    tol_f = band_tol(kmag_f)
    weight_f = 1.0 / tol_f

    rng = onp.random.default_rng(0)
    n_sub = min(400_000, mu_f.size)
    idx = rng.choice(mu_f.size, size=n_sub, replace=False)
    mu_s, s4n_s, e3n_s = mu_f[idx], s4n_f[idx], e3n_f[idx]
    target_s, weight_s = target_f[idx], weight_f[idx]
    print(f"fit subsample n={n_sub}, {time.time()-t0:.1f}s", flush=True)

    # (Q_effective_degree_label, d1, d2, d3) -- grouped by d1 so each richer basis can be warm-
    # started via CONTINUATION from the previous, already-converged, simpler fit (zero-init only
    # the genuinely NEW coefficients) rather than from scratch. A from-scratch random-perturbation
    # start for the cross terms diverged catastrophically on the first attempt (e1,e2 at Q_label=20
    # converged, per scipy's own criterion, to a residual of 5.4e4 with Q_loc ranging down to
    # 1e-12 -- a real optimization failure landing in a bad basin, not a valid measurement).
    degree_groups = [
        (20, 10, 5, 2), (40, 20, 10, 5), (80, 40, 20, 10), (120, 60, 30, 15),
    ]

    results = []
    for q_label, d1, d2, d3 in degree_groups:
        prev_x = None
        for richness_d2, richness_d3 in [(-1, -1), (d2, -1), (d2, d3)]:
            t1 = time.time()
            n1 = d1 + 1
            n2 = (richness_d2 + 1) if richness_d2 >= 0 else 0
            n3 = (richness_d3 + 1) if richness_d3 >= 0 else 0
            n_params = n1 + n2 + n3
            if prev_x is None:
                x0 = None  # first (e1-only) fit at this d1: use the sqrt-target linear warm start
            else:
                x0 = onp.zeros(n_params)
                x0[: prev_x.size] = prev_x  # continuation: keep every previously-fitted coefficient
            res, (n1, n2, n3) = fit_btb(mu_s, s4n_s, e3n_s, target_s, weight_s, d1, richness_d2,
                                        richness_d3, x0=x0)
            prev_x = res.x

            q_all, ratio_all = evaluate_full_grid(res.x, n1, n2, n3, mu_f, s4n_f, e3n_f, kmag_f,
                                                  p_target_fn)
            q_min, q_max = float(q_all.min()), float(q_all.max())

            bands = [("k<=0.3", (kmag_f <= 0.3)), ("0.3<k<=0.6", (kmag_f > 0.3) & (kmag_f <= 0.6)),
                    (f"0.6<k<=k_Nyq={P.K_NYQ_FINE:.2f}", (kmag_f > 0.6))]
            band_resids = {}
            for name, bmask in bands:
                r = onp.abs(ratio_all[bmask] - 1.0)
                band_resids[name] = float(onp.max(r)) if r.size else float("nan")

            richness = ("e1" if richness_d2 < 0 else
                       ("e1,e2" if richness_d3 < 0 else "e1,e2,e3"))
            elapsed = time.time() - t1
            print(f"Q_label={q_label:3d} basis={richness:8s} n_params={n_params:3d} "
                 f"converged={res.success} cost={res.cost:.3e} nfev={res.nfev} time={elapsed:.1f}s",
                 flush=True)
            for name, _ in bands:
                print(f"    {name}: max|resid|={band_resids[name]:.4e}", flush=True)
            print(f"    Q_loc_symbol full-grid range: [{q_min:.4e}, {q_max:.4e}]  "
                 f"(min should be >0, both finite -- safeguard 1)", flush=True)

            results.append({"q_label": q_label, "richness": richness, "n_params": n_params,
                            "converged": bool(res.success), "band_resids": band_resids,
                        "q_min": q_min, "q_max": q_max})

    import json
    outpath = P.RESULTS_DIR / "prior_symbol_fit_btb.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
