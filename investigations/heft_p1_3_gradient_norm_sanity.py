"""PHASE_INFERENCE.md P1.3 -- gradient norm sanity: |d(lnL)/d(s_k)| should scale roughly as
1/P_lin(k) from the prior, plus a likelihood term. Report the ratio of the two contributions by
k-shell; if the prior term dominates everywhere, the data is not informing the reconstruction.

Reuses the SAME small test config as P1.1 (heft_diff_forward.py: RES=16, BOXSIZE=200) for
consistency and cheapness -- this is a diagnostic, not a gate requiring production scale.

P_lin(k) built via the SAME DiscoDJ pattern already established and empirically verified
elsewhere in this project (`sampler_premise_posterior.build_p_target_grid`: `dj.with_linear_ps(
transfer_function="Eisenstein-Hu").evaluate_linear_ps(a=1.0, k)`, `Var(delta_hat(k)) = P(k)*
res^6/boxsize^3` confirmed empirically there to <0.2% via 200 realizations) -- NOT imported
directly from that file, since it is hardcoded to a DIFFERENT investigation track's own cosmology
(`sampler_premise_forward.COSMO_KWARGS`); rebuilt here with `heft_common.QUIJOTE_COSMO_KWARGS`
instead, avoiding the exact cross-track cosmology-mismatch bug that file's own docstring warns
about. `evaluate_linear_ps(1.0, ...)` matches this whole HEFT track's own established growth
convention (`growth_convention="d_L scaled to z=0 (D(a=1)=1)"`, HEFT_RESULTS.md's own config
hash) -- consistent, not a new assumption.

Per this project's own "aggregate before ratioing" standing rule: sum |grad|^2 within each
k-shell FIRST, then take the ratio of the two shell sums -- never a per-mode ratio.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_p_lin_grid, build_whitening_heft

N_KBINS = 8


def main():
    print(f"=== P1.3 gradient-norm sanity (RES={RES}, BOXSIZE={BOXSIZE}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)

    p_lin, weight, kmag = build_p_lin_grid(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    norm = RES ** 6 / BOXSIZE ** 3
    inv_var = weight / (p_lin * norm)

    def log_prior(s_hat):
        return -0.5 * jnp.sum(inv_var * jnp.abs(s_hat) ** 2)

    bias_vec = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, bias_vec)

    _, _, _, draw_prior_s_hat = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)          # genuine P_lin(k)-consistent draw (P2.2),
    s_hat_start = draw_prior_s_hat(rng)          # not the earlier arbitrary N(0,0.05^2) field
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    noise_var = float(jnp.var(d_target)) * 1.0 + 1e-6   # SNR~1 placeholder (was 5% -- see
    # PHASE_RESULTS.md's own P1.3 writeup: the earlier value was artificially tiny, not physical)
    log_likelihood = make_loglik(forward, d_target, noise_var)

    print("--- computing grad(log_prior) and grad(log_likelihood) at s_hat_start ---", flush=True)
    grad_prior = jax.grad(log_prior)(s_hat_start)
    grad_lik = jax.grad(log_likelihood)(s_hat_start)

    grad_prior_p2 = onp.asarray(jnp.abs(grad_prior) ** 2)
    grad_lik_p2 = onp.asarray(jnp.abs(grad_lik) ** 2)
    kmag_np = onp.asarray(kmag)

    k_f = 2 * onp.pi / BOXSIZE
    k_nyq = onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, N_KBINS + 1)

    print(f"\n{'k_lo':>8} {'k_hi':>8} {'n_modes':>9} {'sum|grad_prior|^2':>18} "
         f"{'sum|grad_lik|^2':>16} {'lik/prior ratio':>16}", flush=True)
    for i in range(N_KBINS):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        sp = float(grad_prior_p2[mask].sum())
        sl = float(grad_lik_p2[mask].sum())
        ratio = sl / sp if sp > 0 else float("nan")
        print(f"{lo:8.4f} {hi:8.4f} {n:9d} {sp:18.4e} {sl:16.4e} {ratio:16.4e}", flush=True)

    total_prior = float(grad_prior_p2.sum())
    total_lik = float(grad_lik_p2.sum())
    print(f"\ntotal: sum|grad_prior|^2={total_prior:.4e}  sum|grad_lik|^2={total_lik:.4e}  "
         f"ratio={total_lik/total_prior:.4e}", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
