"""PHASE_INFERENCE.md P3.1 -- MAP from a WIENER-FILTER warm start, not from a perturbed truth.

Why this is the honest version of the test: every warm start used so far was `x_hat_true + noise`,
which requires knowing the answer. A Wiener filter is a legitimate estimator computable from the
DATA ALONE, so "WF -> MAP" is a real inference workflow -- and it is exactly this project's own
ATLAS x LocalPM integration (`ATLAS_WIENER_WARMSTART.md`, `wiener_filter_warmstart.py`, ported from
`~/ATLAS/cg_wiener`'s validated Tier-2 DESI machinery) applied to the HEFT forward model instead of
the raw-density one.

ONE adaptation is needed. ATLAS's own operator takes a SCALAR gain `f` (there, `b1*D(z_obs)`;
in the raw-density port, `D(a_end)`), because its observable responds to the initial field with a
single overall factor at linear order. The HEFT composite does NOT: `d_g = sum_i b_i * O_i` mixes
operators with genuinely different scale dependence (`O_lap` alone carries an explicit `k^2`), so
its linear response to `s` is k-DEPENDENT. Modelling that with one scalar would misweight the whole
filter.

So the response is CALIBRATED, not assumed -- and calibrated the way a real pipeline does it, on an
INDEPENDENT simulation rather than on the data's own truth:
    T(k)     = <d_cal(k) conj(s_cal(k))> / <|s_cal(k)|^2>      (linear transfer)
    N_eff(k) = <|d_cal(k) - T(k) s_cal(k)|^2>                   (everything not linearly predictable)
with `s_cal` a fresh prior draw, both aggregated within each k-shell BEFORE ratioing (this
project's own standing rule). `N_eff` absorbs the model's own nonlinearity, which at this
configuration dominates the declared measurement noise by orders of magnitude.

The filter is then the exact solution of the same normal equations ATLAS's PCG solves, for the case
where signal, noise and response are all diagonal in k (no mask, no spatially-varying depth -- the
case this box actually is):
    s_WF(k) = T(k) S(k) / (T(k)^2 S(k) + N_eff(k)) * d(k),     S(k) = Var(s_hat(k)) = P_lin(k)*norm
CROSS-CHECKED against `wiener_filter_warmstart.solve_wiener_filter` in the constant-T /
constant-N limit where the two must agree -- so the reuse of the validated ATLAS machinery is
verified, not merely asserted.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (TRUE_BIAS, _FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF,
                           rAcosdphi_by_kshell, assert_descent_direction, run_map_lbfgs,
                           gate_table)
from hyppm.inference import wiener_filter_warmstart as wfw


def calibrate_response(forward, draw_prior_s_hat, rng, kmag, k_edges, n_real=1):
    """Shell-averaged linear transfer T(k) and residual (non-linearly-predictable) power N_eff(k),
    measured on INDEPENDENT prior draws -- never on the data's own truth."""
    kmag_np = onp.asarray(kmag)
    num_T = onp.zeros(len(k_edges) - 1)
    den_T = onp.zeros(len(k_edges) - 1)
    for _ in range(n_real):
        s_cal = draw_prior_s_hat(rng)
        d_cal = jax.lax.stop_gradient(forward(s_cal))
        d_hat = onp.asarray(jnp.fft.rfftn(d_cal))
        s_np = onp.asarray(s_cal)
        for i in range(len(k_edges) - 1):
            m = (kmag_np >= k_edges[i]) & (kmag_np < k_edges[i + 1])
            if m.sum() == 0:
                continue
            num_T[i] += onp.sum(onp.real(d_hat[m] * onp.conj(s_np[m])))
            den_T[i] += onp.sum(onp.abs(s_np[m]) ** 2)
    T_shell = onp.where(den_T > 0, num_T / onp.where(den_T > 0, den_T, 1.0), 0.0)

    # second pass for N_eff at the fitted T (needs T first)
    num_N = onp.zeros(len(k_edges) - 1)
    cnt_N = onp.zeros(len(k_edges) - 1)
    rng2 = onp.random.default_rng(12345)
    for _ in range(n_real):
        s_cal = draw_prior_s_hat(rng2)
        d_cal = jax.lax.stop_gradient(forward(s_cal))
        d_hat = onp.asarray(jnp.fft.rfftn(d_cal))
        s_np = onp.asarray(s_cal)
        for i in range(len(k_edges) - 1):
            m = (kmag_np >= k_edges[i]) & (kmag_np < k_edges[i + 1])
            if m.sum() == 0:
                continue
            resid = d_hat[m] - T_shell[i] * s_np[m]
            num_N[i] += onp.sum(onp.abs(resid) ** 2)
            cnt_N[i] += m.sum()
    N_shell = onp.where(cnt_N > 0, num_N / onp.where(cnt_N > 0, cnt_N, 1.0), 0.0)
    return T_shell, N_shell


def shell_to_grid(shell_vals, kmag, k_edges):
    """Broadcast a per-shell quantity onto the full rfft grid (nearest shell; flat outside)."""
    kmag_np = onp.asarray(kmag)
    out = onp.zeros(kmag_np.shape)
    out[...] = shell_vals[-1]
    for i in range(len(k_edges) - 1):
        m = (kmag_np >= k_edges[i]) & (kmag_np < k_edges[i + 1])
        out[m] = shell_vals[i]
    out[kmag_np < k_edges[0]] = shell_vals[0]
    return out


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 250

    print(f"=== P3.1 MAP from a WIENER-FILTER warm start (RES={RES}, BOXSIZE={BOXSIZE}, "
          f"noise_frac={noise_frac:.1e}, n_iters={n_iters}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_target = jax.lax.stop_gradient(forward(s_hat_true))     # THE DATA
    var_d = float(jnp.var(d_target))
    noise_var = var_d * noise_frac + 1e-12
    log_likelihood = make_loglik(forward, d_target, noise_var)

    def neg_log_post_x(x_hat):
        return -(log_prior_whitened(x_hat) + log_likelihood(x_hat_to_s_hat(x_hat)))

    val_and_grad = jax.value_and_grad(neg_log_post_x)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges_report = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    # ---- calibrate the response on INDEPENDENT realizations (no truth used) ----
    print("\n--- calibrating T(k), N_eff(k) on independent prior draws (no truth used) ---",
          flush=True)
    rng_cal = onp.random.default_rng(777)
    T_shell, N_shell = calibrate_response(forward, draw_prior_s_hat, rng_cal, kmag, k_edges_cal)
    for i in range(len(k_edges_cal) - 1):
        print(f"  k=[{k_edges_cal[i]:.4f},{k_edges_cal[i+1]:.4f})  T={T_shell[i]:+.5e}  "
              f"N_eff={N_shell[i]:.5e}", flush=True)

    p_lin, weight, _ = build_p_lin_grid(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    norm = RES ** 6 / BOXSIZE ** 3
    S_grid = onp.asarray(p_lin) * norm                    # Var(s_hat(k)) under the prior
    S_grid = onp.where(onp.isfinite(S_grid), S_grid, 0.0)  # k=0 was set to inf in build_p_lin_grid
    T_grid = shell_to_grid(T_shell, kmag, k_edges_cal)
    N_grid = shell_to_grid(N_shell, kmag, k_edges_cal)

    # ---- the Wiener filter (diagonal-in-k form of ATLAS's own normal equations) ----
    d_hat = onp.asarray(jnp.fft.rfftn(d_target))
    denom = T_grid ** 2 * S_grid + N_grid
    wf_kernel = onp.where(denom > 0, T_grid * S_grid / onp.where(denom > 0, denom, 1.0), 0.0)
    s_hat_wf = jnp.asarray(wf_kernel * d_hat)

    # ---- cross-check the reuse: in the constant-T / constant-N limit our diagonal filter must
    # reproduce ATLAS's own PCG solver (wiener_filter_warmstart.solve_wiener_filter) ----
    print("\n--- cross-check vs ATLAS PCG solver in the scalar-gain / uniform-noise limit ---",
          flush=True)
    # UNITS: ATLAS's `S_grid` and `ninv_scalar` are in REAL-SPACE variance units (its `S_grid` is
    # applied as `irfft(rfft(x)*S)` and its `ninv_scalar` is `1/Var(d_obs)`), whereas `S_grid`/
    # `N_shell` here are per-RFFT-COEFFICIENT variances. For a real field on n=res^3 cells,
    # `mean|x_hat(k)|^2 = n*Var(x)`, so the two conventions differ by exactly `n`.
    # (Its PCG then "converges in 1 iteration" -- correct, not suspicious: for a fully diagonal
    # system the mean-noise preconditioner IS the exact inverse.)
    n_cells = RES ** 3
    f_scalar = float(onp.median(T_shell[T_shell != 0]))
    n_scalar = float(onp.median(N_shell[N_shell != 0]))
    delta_wf_atlas, info = wfw.solve_wiener_filter(
        d_target, jnp.asarray(onp.where(onp.isfinite(S_grid), S_grid, 0.0) / n_cells),
        n_cells / n_scalar, f_scalar, RES, BOXSIZE, tol=1e-10, max_iter=500, verbose=False)
    denom_c = f_scalar ** 2 * S_grid + n_scalar
    kern_c = onp.where(denom_c > 0, f_scalar * S_grid / onp.where(denom_c > 0, denom_c, 1.0), 0.0)
    s_hat_c = jnp.asarray(kern_c * d_hat)
    delta_c = jnp.fft.irfftn(s_hat_c, s=(RES, RES, RES))
    rel = float(jnp.linalg.norm(delta_c - delta_wf_atlas) / jnp.linalg.norm(delta_wf_atlas))
    print(f"  PCG converged={info['converged']} in {info['n_iter']} iters; "
          f"diagonal-vs-PCG rel diff = {rel:.3e}  {'AGREE' if rel < 1e-4 else 'DISAGREE'}",
          flush=True)

    # ---- what does the WF alone achieve? ----
    x_wf = s_hat_to_x_hat(s_hat_wf)
    gate_table(x_wf, x_hat_to_s_hat, s_hat_true, kmag, k_edges_report, "WIENER FILTER alone")
    print(f"  loss at WF start = {float(neg_log_post_x(x_wf)):.6e}", flush=True)

    # ---- MAP from the WF warm start ----
    fisher_scaled = _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / noise_var
    mass_hat = build_mass_hat(_FISHER_K_CENTERS, fisher_scaled, RES, BOXSIZE)
    print("\n--- descent-direction gate ---", flush=True)
    _, g0 = val_and_grad(x_wf)
    assert_descent_direction(neg_log_post_x, x_wf, g0, mass_hat, label=", WF start")

    print("\n--- MAP optimization from the WF warm start (L-BFGS) ---", flush=True)
    x_final = run_map_lbfgs(neg_log_post_x, val_and_grad, x_wf, mass_hat, s_hat_true,
                            x_hat_to_s_hat, kmag, k_edges_report, n_iters, label="wf")
    gate_table(x_final, x_hat_to_s_hat, s_hat_true, kmag, k_edges_report, "MAP from WF, final")
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
