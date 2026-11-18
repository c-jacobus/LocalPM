"""Is the MAP failure about FITTING THE BIAS PARAMETERS, or about the PHASES? And can we fix the
bias and fit phase alone?

MOTIVATION. `PHASE_RESULTS.md`'s consolidated state has two failures that were never cleanly
separated: (i) profiling the 262,144-dim field then estimating 5 bias coefficients biases them by
`50-113 sigma` (Neyman-Scott, fixed by marginalizing), and (ii) MAP on the field lands in basins
whose low-`k` phase is wrong, separated by a `1528`-nat barrier. Whether (ii) is CAUSED by (i) --
i.e. whether the phase problem is a bias-estimation problem in disguise -- decides what to build
next, and it had not been tested.

**Half the answer is already in the code, and it is worth stating before any run.**
`heft_p3_1_map.py:424` builds `forward = make_forward(..., TRUE_BIAS)` and line 429 builds
`d_target` from that SAME function, so every phase result in that file -- the basins, the barrier,
`r[modew] ~ 0.03` -- was measured with the bias vector FIXED AT ITS EXACT TRUE VALUE, for both the
mock and the fit. "Fix bias and fit phase" is not an untried idea; it is the configuration the MAP
driver has always run. So the phase failure is NOT caused by fitting bias.

**What that leaves, and what this script measures.** `PHASE_RESULTS.md`'s established item (c)
already localizes the phase error to the QUADRATIC bias OPERATORS rather than advection ("arm C vs
B vs A; `med|dphi|` 0 -> 0.146-0.522 rad, growing with k"), but that was measured by changing the
DYNAMICS arm, not by ablating the operators themselves. There is a structural reason to suspect
them directly: `O_delta2 ~ delta^2` and `O_s2 ~ s^2` are QUADRATIC, so they are insensitive to the
sign of the field at leading order -- squaring genuinely destroys phase information, which is
exactly the mechanism that produces multiple basins. If that is the cause, phase recovery should
improve as the quadratic operators are removed from the problem, with the bias vector known
exactly in every arm.

ARMS. The bias preset is applied to BOTH the mock and the fit, so the coefficients are exactly
known and bias-fitting is never the variable:

  full    {1.0, 0.8, 0.3, 0.2, 0.1}   the TRUE_BIAS baseline -- reproduces the known result
  nolap   {1.0, 0.8, 0.3, 0.2, 0.0}   isolates O_lap
  linear  {1.0, 0.8, 0.0, 0.0, 0.1}   quadratics OFF -- the decisive arm
  matter  {1.0, 0.0, 0.0, 0.0, 0.0}   pure matter density -- the cleanest limit
  bfit    {1.0, 0.8, 0.3, 0.2, 0.1} in the mock, b PROFILED analytically in the fit

`bfit` is the control the question demands explicitly: if `full` and `bfit` give the same phase,
bias-fitting is confirmed irrelevant to the phase channel by direct measurement, not just by
reading line 424.

CONVENTIONS RESPECTED (each one has already cost this track real time):
  * descent is `-conj(g)`; `run_map_lbfgs` conjugates internally, so it is handed the RAW
    `jax.value_and_grad` and never a pre-conjugated gradient.
  * the preconditioner is measured AT THE ACTIVE CONFIG via `build_mass_for_config` --
    `_FISHER_VALS_REF` is hardcoded for RES=16 and is silently meaningless elsewhere.
  * the phase statistic reported is `cos(dphi)` and `med|dphi|`, NOT shell-aggregated `r`
    (retired as a phase statistic: `r_shell < 1` by Cauchy-Schwarz whenever the per-mode gain
    varies within a shell, even at exactly zero phase error).
  * REAL noise is injected into `d_target`. The standing trap in this track is that every earlier
    result used `d_target = forward(s_true)` exactly with a noise-weighted likelihood, which
    flatters estimators that differentiate the data.
  * `noise_var = var(d_arm) * noise_frac` is per-arm, so every arm is compared at the SAME
    per-mode signal-to-noise rather than the same absolute noise -- the right normalization for
    "is phase recoverable in this model", since the arms have genuinely different signal variance.

Usage: HEFT_RES=64 HEFT_BOXSIZE=200 python3 heft_p3_1_bias_vs_phase.py <arm> [n_iters] [noise_frac]
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import (RES, BOXSIZE, make_forward, make_forward_deposited, make_loglik,
                               build_q_grid)
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES
from hyppm.inference.heft_bias_profile import profile_bias_and_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import (rAcosdphi_by_kshell, build_mass_for_config, run_map_lbfgs,
                           assert_descent_direction)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

ARMS = {
    "full":   {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1},
    "nolap":  {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.0},
    "linear": {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.0, "O_s2": 0.0, "O_lap": 0.1},
    "matter": {"O_1": 1.0, "O_delta": 0.0, "O_delta2": 0.0, "O_s2": 0.0, "O_lap": 0.0},
    "bfit":   {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1},
}


def med_abs_dphi(s_hat, s_true, kmag, k_edges):
    """Median |dphi| per shell, amplitude-UNweighted -- the companion statistic to cos(dphi)."""
    kmag_np = onp.asarray(kmag)
    sh, st = onp.asarray(s_hat), onp.asarray(s_true)
    out = []
    for i in range(len(k_edges) - 1):
        m = (kmag_np >= k_edges[i]) & (kmag_np < k_edges[i + 1])
        if m.sum() == 0:
            continue
        d = onp.angle(sh[m]) - onp.angle(st[m])
        d = onp.abs((d + onp.pi) % (2 * onp.pi) - onp.pi)
        out.append(float(onp.median(d)))
    return out


def main():
    arm = sys.argv[1]
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    noise_frac = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-1
    assert arm in ARMS, f"unknown arm {arm}; choose from {list(ARMS)}"
    bias = ARMS[arm]
    profile_b = (arm == "bfit")

    print(f"=== bias-vs-phase decomposition: arm={arm} (RES={RES}, BOXSIZE={BOXSIZE}, "
          f"noise_frac={noise_frac:.1e}, n_iters={n_iters}, "
          f"b {'PROFILED in the fit' if profile_b else 'FIXED at truth'}) ===", flush=True)
    print(f"    bias preset: {bias}", flush=True)

    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    fwd_fixed = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, bias)
    s2x, x2s, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    # ---- mock: SAME bias preset, with REAL injected noise (the corrected convention) ----
    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_clean = jax.lax.stop_gradient(fwd_fixed(s_hat_true))
    var_d = float(jnp.var(d_clean))
    noise_var = var_d * noise_frac + 1e-12
    noise = onp.random.default_rng(12345).normal(scale=onp.sqrt(noise_var), size=d_clean.shape)
    d_target = d_clean + jnp.asarray(noise)
    print(f"    var(d_clean)={var_d:.6e}  noise_var={noise_var:.6e}  "
          f"rms(noise)/rms(d)={onp.sqrt(noise_var)/onp.sqrt(var_d):.4f}", flush=True)

    # ---- likelihood: fixed-b, or analytically profiled b (the `bfit` control) ----
    if profile_b:
        fwd_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)
        inv_var = 1.0 / noise_var

        def log_likelihood(s_hat):
            dep = fwd_dep(s_hat)
            _b, ll = profile_bias_and_loglik(dep, d_target, inv_var)
            return ll
    else:
        log_likelihood = make_loglik(fwd_fixed, d_target, noise_var)

    def neg_log_post_x(x_hat):
        return -(log_prior_whitened(x_hat) + log_likelihood(x2s(x_hat)))

    val_and_grad = jax.value_and_grad(neg_log_post_x)          # RAW -- conjugated inside L-BFGS

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    # ---- preconditioner measured AT THIS CONFIG (not the RES=16 hardcoded table) ----
    x_true = s2x(s_hat_true)
    def loglik_x(x_hat):
        return log_likelihood(x2s(x_hat))
    t0 = time.time()
    mass_hat = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)
    print(f"    mass measured in {time.time()-t0:.1f}s, range "
          f"[{float(jnp.min(mass_hat)):.4e}, {float(jnp.max(mass_hat)):.4e}]", flush=True)

    # ---- identical cold start for every arm (same rng stream position) ----
    x_start = s2x(draw_prior_s_hat(onp.random.default_rng(7)))
    _, g0 = val_and_grad(x_start)
    assert_descent_direction(neg_log_post_x, x_start, g0, mass_hat, label=f", arm={arm}")

    def report(x, label):
        s = x2s(x)
        tbl = rAcosdphi_by_kshell(s, s_hat_true, kmag, k_edges)
        med = med_abs_dphi(s, s_hat_true, kmag, k_edges)
        print(f"  [{label}] -lnP={float(neg_log_post_x(x)):.6e}", flush=True)
        print(f"    {'shell':>22s} {'n':>7s} {'cos(dphi)':>10s} {'med|dphi|':>10s} "
              f"{'A':>8s} {'r':>8s}", flush=True)
        rows = []
        for (lo, hi, n, r, A, c), md in zip(tbl, med):
            print(f"    [{lo:7.4f},{hi:7.4f}) {n:7d} {c:10.4f} {md:10.4f} {A:8.4f} {r:8.4f}",
                  flush=True)
            rows.append({"k_lo": lo, "k_hi": hi, "n": n, "cos_dphi": float(c),
                         "med_abs_dphi": md, "A": float(A), "r": float(r)})
        return rows, float(neg_log_post_x(x))

    rows_start, nlp_start = report(x_start, "COLD START")
    t1 = time.time()
    x_map = run_map_lbfgs(neg_log_post_x, val_and_grad, x_start, mass_hat, s_hat_true, x2s,
                          kmag, k_edges, n_iters, label=f"arm={arm}")
    t_map = time.time() - t1
    rows_map, nlp_map = report(x_map, "MAP")

    # truth-start reference: what the SAME objective gives when handed the answer
    rows_truth, nlp_truth = report(x_true, "AT TRUTH")

    out = {"arm": arm, "bias": bias, "profile_b": profile_b, "res": RES, "boxsize": BOXSIZE,
           "noise_frac": noise_frac, "n_iters": n_iters, "t_map_s": t_map,
           "var_d": var_d, "noise_var": noise_var,
           "nlp_start": nlp_start, "nlp_map": nlp_map, "nlp_truth": nlp_truth,
           "start": rows_start, "map": rows_map, "truth": rows_truth}
    p = RESULTS_DIR / f"heft_bias_vs_phase_{arm}_res{RES}_nf{noise_frac:g}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\nMAP wall {t_map:.1f}s; saved {p}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
