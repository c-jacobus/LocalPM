"""MULTISCALE_LIKELIHOOD.md T2 (known-answer test) and G3/G4 gates for the HMC/PT engine.

A linear-Gaussian surrogate with the collapse problem's dimensionality (RES = 128 whitened complex
rfft field), prior, noise level (n_bar = 3e-4 white noise) and a tracer-like linear response
`T(k) = 2 exp(-(k/0.3)^2)` (sec 57.1 measured T = 1.9 / 2.0 / 1.3 / 0.06 / 0.002 across shells):

    g_hat(k) = a(k) x(k),   a = T(k) * c(k),   c the whitening factor (s_hat = c x)
    U_W(x)   = 0.5 sum |x|^2 + 0.5 norm_ll sum_k W(k) wH |a x - D|^2

For every INTERIOR rfft mode (hermitian weight 2) and ANY taper W the posterior is Gaussian, per
real component: precision lam = 1 + 2 norm_ll W a^2, mean = 2 norm_ll W a D / lam. So the exact
posterior (W = 1), every Route B rung and the Route A A-avg target (W = sum_l w_l |W_l|^2) are all
known in closed form. The kz = 0 and Nyquist planes carry Hermitian-pair redundancy and are excluded
from the metrics (their posterior is not a per-entry product); they are ~2% of modes.

Gates (plan sec 8.4):
  G3  prior-only target, deliberately NON-trivial mass: per-shell E|x|^2 / (analytic) in [0.97,1.03]
  G4  analytic posterior mean and per-shell variance: the chain mean's error measured against its
      own Monte Carlo expectation (chi2/dof ~ 1), the raw relative error, and the variance to 2%.

usage: python hs_t2_surrogate.py [N_ITER]
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hs_pt_engine import ScalePT
from hyppm.tracer import hs_multiscale_lik as MSL

RES, BOX, N_BAR = 128, 250.0, 3.0e-4
OUTJ = Path(__file__).resolve().parent.parent / "results"
SHELLS = onp.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def main():
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    OUTJ.mkdir(parents=True, exist_ok=True)
    dx = BOX / RES
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kvb = onp.broadcast_arrays(*kv)
    kmag = onp.sqrt(sum(k ** 2 for k in kvb))
    wH = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    interior = wH == 2
    c = onp.asarray(x2s(jnp.ones(kmag.shape, dtype=jnp.complex128)))
    assert onp.allclose(c.imag, 0.0), "whitening factor is not real"
    c = c.real
    a = 2.0 * onp.exp(-(kmag / 0.3) ** 2) * c
    sigma2 = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * sigma2)
    rng = onp.random.default_rng(0)
    x_true = s2x(draw(rng)).at[0, 0, 0].set(0.0)
    noise = jnp.fft.rfftn(jnp.asarray(rng.normal(scale=onp.sqrt(sigma2), size=(RES,) * 3)))
    D = jnp.asarray(a) * x_true + noise
    aj, wHj = jnp.asarray(a), jnp.asarray(wH)
    SH = [(kmag >= lo) & (kmag < hi) & interior for lo, hi in zip(SHELLS[:-1], SHELLS[1:])]

    # sanity: the momentum/draw convention -- E|s2x(draw)|^2 on interior modes (the prior's own)
    dd = onp.mean([float(onp.mean(onp.abs(onp.asarray(s2x(draw(onp.random.default_rng(i)))))
                                  [interior] ** 2)) for i in range(4)])
    print(f"  draw convention: E|x|^2 on interior modes = {dd:.4f} (prior density exp(-|x|^2/2) "
          f"per complex entry gives 2)", flush=True)

    def analytic(W, nl):
        lam = 1.0 + 2.0 * nl * W * a ** 2
        mean = 2.0 * nl * W * a * onp.asarray(D) / lam
        return lam, mean

    def make_rpg(nl):
        def U(x, W):
            r = aj * x - D
            rpow = wHj * jnp.abs(r) ** 2
            return 0.5 * jnp.sum(jnp.abs(x) ** 2) + 0.5 * nl * jnp.sum(W * rpow), rpow
        vg = jax.jit(jax.value_and_grad(U, has_aux=True))
        pu = jax.jit(lambda x: 0.5 * jnp.sum(jnp.abs(x) ** 2))

        def rpg(x, W):
            (u, rpow), g = vg(x, W)
            return rpow, jnp.conj(g), pu(x), None
        return rpg, pu

    def draw_p(r):
        return s2x(draw(r))

    band = jnp.asarray(kmag > 0)

    def run_chain(tag, W_list, nl, n_iter, M_list, betas, n_leap=40, burn=None):
        """one PT object; with a single rung it is plain HMC. Returns per-rung sample stats."""
        rpg, pu = make_rpg(nl)
        taper = {b: jnp.asarray(W) for b, W in zip(betas, W_list)}
        pt = ScalePT(rpg, pu, lambda b: taper[b], nl, draw_p, jnp.asarray(M_list[0]), band,
                     betas, n_leap=n_leap, eps0=0.03, seed=1)
        # per-rung mass: the rung's own exact precision (a non-trivial, legitimate choice)
        masses = [jnp.asarray(m) for m in M_list]
        pt.init([s2x(draw(onp.random.default_rng(100 + j))).at[0, 0, 0].set(0.0)
                 for j in range(len(betas))])
        burn = n_iter // 5 if burn is None else burn
        acc_m = [onp.zeros(kmag.shape, complex) for _ in betas]
        acc_2 = [onp.zeros(kmag.shape) for _ in betas]
        n = 0
        t0 = time.time()
        for it in range(n_iter):
            for j, r in enumerate(pt.rungs):
                pt.M = masses[j]
                pt.hmc_step(r, adapt=it < burn // 2)
            if len(betas) > 1:
                pt.swap_sweep()
            if it >= burn:
                for j, r in enumerate(pt.rungs):
                    xx = onp.asarray(r.x)
                    acc_m[j] += xx
                    acc_2[j] += onp.abs(xx) ** 2
                n += 1
        st = pt.status()
        out = []
        for j, (W, M) in enumerate(zip(W_list, M_list)):
            lam, mean = analytic(W, nl)
            mh = acc_m[j] / n
            e2 = acc_2[j] / n
            var_h = e2 - onp.abs(mh) ** 2                 # sample E|x - mean|^2 per mode
            rows = []
            for m in SH:
                v_an = onp.sum(2.0 / lam[m])              # E|x - m|^2, two components
                err2 = onp.sum(onp.abs(mh[m] - mean[m]) ** 2)
                rel = onp.sqrt(err2 / max(onp.sum(onp.abs(mean[m]) ** 2), 1e-300))
                chi = err2 / (v_an / n)                   # ~ 1/(efficiency): 1 for iid samples
                rows.append(dict(rel_mean=float(rel), chi2_mc=float(chi),
                                 var_ratio=float(onp.sum(var_h[m]) / v_an)))
            out.append(rows)
            print(f"  [{tag}] rung {j} beta {betas[j]:.3f}: "
                  + " | ".join(f"relmean {r['rel_mean']:.1e} chi2mc {r['chi2_mc']:.2f} "
                               f"var {r['var_ratio']:.3f}" for r in rows), flush=True)
        print(f"  [{tag}] {n_iter} its, {time.time()-t0:.0f}s, status {json.dumps(st)}",
              flush=True)
        return out, st

    res = {}
    # G3: prior only (norm_ll = 0), mass = the exact-posterior precision (deliberately non-trivial)
    lam_exact, _ = analytic(onp.ones(kmag.shape), norm_ll)
    g3, _ = run_chain("G3 prior-only, non-trivial mass", [onp.ones(kmag.shape)], 0.0, n_iter,
                      [lam_exact], [1.0])
    res["G3"] = g3
    # G4a: plain HMC on the exact posterior, mass = exact precision
    g4, _ = run_chain("G4 exact posterior, HMC", [onp.ones(kmag.shape)], norm_ll, n_iter,
                      [lam_exact], [1.0])
    res["G4_hmc"] = g4
    # G4b: Route B -- four rungs, cold rung exact; hot rungs tapered at k_max = 0.6, 0.3, 0.15
    kmax_of = {1.0: None, 0.66: 0.6, 0.33: 0.3, 0.0: 0.15}
    betas = [1.0, 0.66, 0.33, 0.0]
    Ws = [onp.ones(kmag.shape) if kmax_of[b] is None else smoothstep_taper(kmag, kmax_of[b], 6.0) ** 2
          for b in betas]
    Ms = [analytic(W, norm_ll)[0] for W in Ws]
    g4b, stb = run_chain("G4 Route B scale PT", Ws, norm_ll, n_iter, Ms, betas)
    res["G4_pt"] = g4b
    res["G4_pt_status"] = stb
    # G4c: Route A A-avg at Table D1's final row -- its own (conservative) posterior
    w_fin = MSL.check_weights(MSL.WeightSchedule()(1e9))
    Weff = sum(w_fin[l] * onp.abs(MSL.box_window(l, kvb, dx)) ** 2 for l in range(MSL.L_LEVELS))
    g4c, _ = run_chain("G4 Route A A-avg, final weights", [Weff], norm_ll, n_iter,
                       [analytic(Weff, norm_ll)[0]], [1.0])
    res["G4_routeA_avg"] = g4c
    res["Weff_final_row_by_shell"] = [float(onp.mean(Weff[m])) for m in SH]
    json.dump(res, open(OUTJ / "T2_gates.json", "w"), indent=1)
    print(f"  A-avg final-row effective taper by shell: "
          + " ".join(f"{v:.3f}" for v in res["Weff_final_row_by_shell"]), flush=True)
    print(f"  wrote {OUTJ / 'T2_gates.json'}", flush=True)


if __name__ == "__main__":
    main()
