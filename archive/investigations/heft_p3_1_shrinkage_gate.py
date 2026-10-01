"""P3.1's gate, RESTATED so it is testable at any noise level.

The gate as written (`r>0.999`, `|A-1|<1e-3`) is a NOISELESS-RECOVERY criterion: it asks the MAP to
equal the truth. But at any nonzero declared noise the MAP is SUPPOSED to differ from the truth, by
the shrinkage the prior imposes -- so that gate can only ever pass in the `noise_frac -> 0` limit,
and "FAIL" at finite noise carries no information about whether anything is wrong.

The testable statement is: **does the MAP match the shrinkage the model analytically predicts at
the declared noise?** In the whitened variable the prior has unit curvature per real dof and the
likelihood has curvature `F(k)` (the Fisher), so near the optimum the posterior precision is
`1+F(k)`; the likelihood's own peak is at `x_true` (exactly, since `d_target = forward(s_true)` has
zero residual) and the prior's is at 0, so the MAP satisfies

    (1 + F(k)) x_MAP(k) = F(k) x_true(k)   =>   x_MAP(k) = [F(k)/(1+F(k))] x_true(k)

i.e. the predicted amplitude ratio is `A_pred(k) = F(k)/(1+F(k))`, and the predicted fractional
shrinkage is `1-A_pred = 1/(1+F(k))`. This is checkable at EVERY noise level, and it is the thing
one actually wants to verify about a MAP estimator.

`F(k)` is measured here directly on the SAME k-shells the gate reports on (a random-sign/Rademacher
Hutchinson probe of the log-likelihood's own curvature at `s_true`, central FD) -- not interpolated
from the 8-shell probe used for preconditioning, so the comparison is like-for-like.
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
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (TRUE_BIAS, rAcosdphi_by_kshell, assert_descent_direction,
                           run_map_lbfgs, summarize_r, _FISHER_K_CENTERS, _FISHER_VALS_REF,
                           NOISE_FRAC_REF)

EPS_FD = 1e-2


def measure_fisher_on_shells(grad_ll_x, x_true, kmag, k_edges, seed=42):
    """Per-shell mean diagonal Fisher, on the SAME shells the gate reports on. A Rademacher probe
    `v = +-1/sqrt(n)` on the shell gives `v^T H v = mean_i H_ii` over that shell's own modes (the
    off-diagonal terms cancel in expectation over random signs) -- exactly the per-mode curvature
    the shrinkage formula needs."""
    prng = onp.random.default_rng(seed)
    kmag_np = onp.asarray(kmag)
    out = []
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        v_np = onp.zeros(kmag_np.shape)
        v_np[mask] = prng.choice([-1.0, 1.0], size=n) / onp.sqrt(n)
        v = jnp.asarray(v_np, dtype=jnp.float64)
        gp = grad_ll_x(x_true + EPS_FD * v)
        gm = grad_ll_x(x_true - EPS_FD * v)
        F = -float(jnp.sum(v * jnp.real(gp - gm))) / (2 * EPS_FD)
        out.append((lo, hi, n, F))
    return out


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 400

    print(f"=== P3.1 SHRINKAGE gate (RES={RES}, BOXSIZE={BOXSIZE}, noise_frac={noise_frac:.1e}, "
          f"n_iters={n_iters}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    # `arm` selects the forward model. "full" = the standard config. "C" = the linear, k-diagonal
    # null control (no quadratic bias, no advection), which has essentially NO soft-direction
    # structure -- so whatever `A_meas/A_pred` discrepancy IT shows is PURE SHELL AGGREGATION
    # (Jensen applied to a `c(k)` that varies within the shell, the same Cauchy-Schwarz effect that
    # invalidated `r` as a phase statistic). Running both arms separates that from the eigenvalue-
    # spectrum effect in the measured 150-2920x discrepancy.
    arm = sys.argv[3] if len(sys.argv) > 3 else "full"
    if arm == "C":
        from heft_p3_1_phase_mechanism import make_forward_unadvected, NOQUAD_BIAS
        forward = make_forward_unadvected(q_grid, NOQUAD_BIAS)
    else:
        forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    print(f"forward-model arm: {arm}", flush=True)
    s2x, x2s, log_prior_whitened, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_true = draw(rng)
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    noise_var = var_d * noise_frac + 1e-12
    loglik = make_loglik(forward, d_target, noise_var)

    def loglik_x(x):
        return loglik(x2s(x))

    def nlp(x):
        return -(log_prior_whitened(x) + loglik_x(x))

    vg = jax.value_and_grad(nlp)
    x_true = s2x(s_true)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    print("\n--- measuring F(k) on the REPORT shells at s_true (Rademacher probe, central FD) ---",
          flush=True)
    grad_ll_x = jax.grad(loglik_x)
    t0 = time.time()
    fisher_rows = measure_fisher_on_shells(grad_ll_x, x_true, kmag, k_edges)
    A_pred = []
    print(f"{'k_lo':>8} {'k_hi':>8} {'modes':>7} {'F(k)':>14} {'A_pred=F/(1+F)':>16} "
          f"{'1-A_pred':>12}", flush=True)
    for (lo, hi, n, F) in fisher_rows:
        Ap = F / (1.0 + F)
        A_pred.append(Ap)
        print(f"{lo:8.4f} {hi:8.4f} {n:7d} {F:14.5e} {Ap:16.9f} {1-Ap:12.4e}", flush=True)
    print(f"  ({time.time()-t0:.1f}s)", flush=True)

    # optimize from the truth -- the MAP is nearby, so this isolates "does MAP sit where predicted"
    # from "can the optimizer travel a long way", which is a separate question.
    fisher_scaled = _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / noise_var
    mass_hat = build_mass_hat(_FISHER_K_CENTERS, fisher_scaled, RES, BOXSIZE)
    _, g0 = vg(x_true)
    assert_descent_direction(nlp, x_true, g0, mass_hat, label=", at truth")

    print("\n--- L-BFGS from the truth toward the MAP ---", flush=True)
    x_map = run_map_lbfgs(nlp, vg, x_true, mass_hat, s_true, x2s, kmag, k_edges, n_iters,
                          label="shrinkage")

    tbl = rAcosdphi_by_kshell(x2s(x_map), s_true, kmag, k_edges)
    print("\n--- SHRINKAGE GATE: measured A(k) vs analytically predicted F/(1+F) ---", flush=True)
    print(f"{'k_lo':>8} {'k_hi':>8} {'modes':>7} {'A_meas':>12} {'A_pred':>12} "
          f"{'1-A_meas':>12} {'1-A_pred':>12} {'ratio':>9}", flush=True)
    for (lo, hi, n, r, A, c), Ap in zip(tbl, A_pred):
        ratio = (1 - A) / (1 - Ap) if (1 - Ap) != 0 else float("nan")
        print(f"{lo:8.4f} {hi:8.4f} {n:7d} {A:12.8f} {Ap:12.8f} {1-A:12.4e} {1-Ap:12.4e} "
              f"{ratio:9.3f}", flush=True)
    print("\n(ratio = measured shrinkage / predicted shrinkage; 1.0 means the MAP sits exactly "
          "where the linear-Gaussian posterior says it should)", flush=True)
    r_unw, r_mw, r_min = summarize_r(tbl)
    print(f"\nr(k): unweighted={r_unw:.6f}  mode-weighted={r_mw:.6f}  worst={r_min:.6f}",
          flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
